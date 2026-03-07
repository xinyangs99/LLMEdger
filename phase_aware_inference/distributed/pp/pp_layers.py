from __future__ import annotations
from typing import List, Optional, Tuple
import inspect
import torch
import torch.nn as nn

# partition layers
def partition_layers(num_layers: int, num_stages: int, stage: int) -> Tuple[int, int]:
    per = (num_layers + num_stages - 1) // num_stages
    start = min(stage * per, num_layers)
    end   = min((stage + 1) * per, num_layers)
    return start, end

def _pick_position_bias(out) -> Optional[torch.Tensor]:
    if isinstance(out, (tuple, list)):
        if len(out) >= 3 and torch.is_tensor(out[2]) and out[2].dim() == 4:
            return out[2]
        for j in range(1, min(5, len(out))):
            oj = out[j]
            if torch.is_tensor(oj) and oj.dim() == 4:
                return oj
    return None


@torch.inference_mode()
def _expand_additive_mask(mask: Optional[torch.Tensor],
                          tgt_len: int,
                          dtype: torch.dtype,
                          device) -> Optional[torch.Tensor]:
    if mask is None:
        return None

    if mask.dim() == 4:
        return mask.to(dtype) if mask.dtype != dtype else mask

    # BOOL [B, S]
    if mask.dtype is not torch.bool:
        mask = mask.to(torch.bool)
    ext = mask[:, None, None, :].to(dtype) 
    neg_inf = torch.finfo(dtype).min if dtype.is_floating_point else -1e9
    return (1.0 - ext) * neg_inf


def _accepts_cache_position(mod: nn.Module) -> bool:
    # if has the cache_position arg
    try:
        sig = inspect.signature(mod.forward)
        return "cache_position" in sig.parameters
    except (TypeError, ValueError):
        return False


# encoder pp stage wrappers
class T5EncoderStage(nn.Module):
    def __init__(self, hf_encoder: nn.Module,
                 layer_start: int, layer_end: int,
                 is_first_stage: bool, is_last_stage: bool):
        super().__init__()
        self.is_first = is_first_stage
        self.is_last  = is_last_stage
        self.hf_encoder = hf_encoder

        # Embed only needed on the first stage
        self.embed_tokens = hf_encoder.embed_tokens if (self.is_first and hasattr(hf_encoder, "embed_tokens")) else None
        # Dropout is a submodule of the encoder stack; call it on first stage
        self.dropout = hf_encoder.dropout if self.is_first and hasattr(hf_encoder, "dropout") else None

        # Slice the blocks that belong to this stage
        self.block = nn.ModuleList(hf_encoder.block[layer_start:layer_end])

        # Final LN only when this stage ends at the real end of the encoder
        self.final_layer_norm = (
            hf_encoder.final_layer_norm
            if (self.is_last and layer_end == len(hf_encoder.block))
            else None
        )

    @torch.inference_mode()
    def forward(
        self,
        input_ids: Optional[torch.Tensor],
        hidden_states: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        position_bias_in: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Check inputs
        if self.is_first:
            assert input_ids is not None and hidden_states is None, "first stage expects input_ids"
        else:
            assert input_ids is None and hidden_states is not None, "non-first stage expects hidden_states"

        if self.is_first:
            x = self.embed_tokens(input_ids)
            if getattr(self, "dropout", None) is not None:
                x = self.dropout(x)
        else:
            x = hidden_states

        B, S, D = x.shape
        device, dtype = x.device, x.dtype

        # Additive mask
        ext_mask = _expand_additive_mask(attention_mask, S, dtype, device)

        # cache_position 
        cache_position = torch.arange(S, device=device, dtype=torch.long)
        pass_cache_pos = _accepts_cache_position(self.block[0]) if len(self.block) else False

        # Threaded position_bias 
        position_bias = position_bias_in

        for b in self.block:
            kwargs = dict(
                hidden_states=x,
                attention_mask=ext_mask,
                position_bias=position_bias,
                output_attentions=False,
                return_dict=False,
                use_cache=False,  
            )
            if pass_cache_pos:
                kwargs["cache_position"] = cache_position

            try:
                out = b(**kwargs)
            except TypeError:
                out = b(
                    hidden_states=x,
                    attention_mask=ext_mask,
                    position_bias=position_bias,
                    return_dict=False,
                    use_cache=False,
                )

            # Unpack
            x = out[0] if isinstance(out, (tuple, list)) else out
            pb = _pick_position_bias(out)
            if pb is not None:
                position_bias = pb 

        # Final LN 
        if self.is_last and getattr(self, "final_layer_norm", None) is not None:
            x = self.final_layer_norm(x)

        return x, position_bias


# decoder pp stage wrappers
class T5DecoderStage(nn.Module):
    def __init__(self, decoder: nn.Module, start: int, end: int, *, is_last_stage: bool):
        super().__init__()
        self.block: nn.ModuleList = nn.ModuleList([decoder.block[i] for i in range(start, end)])
        self.final_layer_norm = decoder.final_layer_norm if is_last_stage else None

    @torch.inference_mode()
    def forward(
        self,
        *,
        hidden_states: torch.Tensor,                       
        encoder_hidden_states: torch.Tensor,                
        attention_mask: Optional[torch.Tensor],              
        encoder_attention_mask: Optional[torch.Tensor],     
        past_key_values: Optional[List[Tuple[torch.Tensor]]] = None,
        use_cache: bool = True,
        position_bias: Optional[torch.Tensor] = None,       
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor]]], Optional[torch.Tensor]]:

        x = hidden_states
        B, T, D = x.shape
        device, dtype = x.device, x.dtype

        # ---- helpers ----
        def _past_len_of(pkv_i) -> int:
            if pkv_i is None:
                return 0

            def _find4d(t):
                if torch.is_tensor(t) and t.dim() == 4:
                    return t
                if isinstance(t, (tuple, list)):
                    for el in t:
                        f = _find4d(el)
                        if f is not None:
                            return f
                return None

            k_like = _find4d(pkv_i)
            if k_like is None:
                return 0
            return int(k_like.shape[-2])  

        # Cross-attn mask 
        enc_add_mask = _expand_additive_mask(
            encoder_attention_mask,
            encoder_hidden_states.shape[1],
            dtype,
            device,
        )

        # Decoder self-attn mask:
        dec_self_add_mask = attention_mask
        if dec_self_add_mask is not None and dec_self_add_mask.dim() == 2:
            dec_self_add_mask = _expand_additive_mask(dec_self_add_mask, T, dtype, device)

        new_past = [] if use_cache else None
        pb = position_bias

        pass_cache_pos = _accepts_cache_position(self.block[0]) if len(self.block) else False

        for i, block in enumerate(self.block):
            pkv_i = None if (past_key_values is None) else past_key_values[i]
            prev_len_i = _past_len_of(pkv_i)
            expected_k_i = prev_len_i + T


            if pb is not None and pb.size(-1) != expected_k_i:
                pb = None

            # set cache_position 
            cache_position = torch.arange(prev_len_i, prev_len_i + T, device=device, dtype=torch.long)

            kwargs = dict(
                hidden_states=x,
                attention_mask=dec_self_add_mask,                
                position_bias=pb,                                
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=enc_add_mask,
                past_key_value=pkv_i,
                use_cache=use_cache,
                output_attentions=False,
                return_dict=False,
            )
            if pass_cache_pos:
                kwargs["cache_position"] = cache_position

            try:
                out = block(**kwargs)
            except TypeError:
                out = block(
                    hidden_states=x,
                    attention_mask=dec_self_add_mask,
                    position_bias=pb,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=enc_add_mask,
                    past_key_value=pkv_i,
                    use_cache=use_cache,
                    return_dict=False,
                )


            x = out[0]
            if use_cache and new_past is not None:
                new_past.append(out[1])

            next_pb = _pick_position_bias(out)  
            if next_pb is not None:
                pb = next_pb

        if self.final_layer_norm is not None:
            x = self.final_layer_norm(x)

        return x, new_past, pb
