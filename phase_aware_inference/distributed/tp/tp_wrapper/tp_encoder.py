from typing import Dict, Tuple, Optional
import torch.nn as nn
from transformers.modeling_outputs import BaseModelOutput
import torch.nn.functional as F
from phase_aware_inference.distributed.tp.tp_layers import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from phase_aware_inference.distributed.tp.tp_utils import init_dist, TPGroup
import torch
from transformers import AutoModelForSeq2SeqLM
from phase_aware_inference.distributed.tp.tp_wrapper.tpshim import _TPShim

__all__ = ["T5EncoderBlockTP", "T5EecoderTPWrapper"]

class T5EncoderBlockTP(nn.Module):
    def __init__(self, hf_block: nn.Module, config, tp: TPGroup, dropout_p: float):
        super().__init__()
        self.tp = tp
        n_heads = config.num_heads
        d_kv = config.d_kv

        assert n_heads % int(tp.world_size) == 0, \
            f"num_heads={n_heads} must be divisible by TP={tp.world_size}"

        # norms
        self.ln_attn = hf_block.layer[0].layer_norm
        self.ln_ffn = hf_block.layer[1].layer_norm


        # attention
        attn = hf_block.layer[0].SelfAttention
        wq = attn.q.weight.detach()
        wk = attn.k.weight.detach()
        wv = attn.v.weight.detach()
        wo = attn.o.weight.detach()
        self.model_attn = attn  
        self.q_proj = ColumnParallelLinear(wq, None, tp, gather_output=False)
        self.k_proj = ColumnParallelLinear(wk, None, tp, gather_output=False)
        self.v_proj = ColumnParallelLinear(wv, None, tp, gather_output=False)
        self.o_proj = RowParallelLinear(wo, None, tp, input_is_sharded=True)

        self.num_heads_total = n_heads
        self.num_heads_local = n_heads // tp.world_size
        self.head_dim = d_kv
        self.attn_dropout_p = getattr(attn, "dropout", dropout_p)

        # ----- FFN -----
        ffn_container = hf_block.layer[1]
        ffn_mod = None
        for _, m in ffn_container.named_children():
            cls = m.__class__.__name__
            if cls in ("T5DenseReluDense", "T5DenseGatedActDense"):
                ffn_mod = m
                break
        if ffn_mod is None:
            mods = [m for _, m in ffn_container.named_children()]
            if len(mods) == 1:
                ffn_mod = mods[0]
            else:
                for _, m in ffn_container.named_children():
                    if isinstance(m, nn.Module):
                        ffn_mod = m
                        break
        if ffn_mod is None:
            raise RuntimeError("Could not locate FFN module inside T5LayerFF")

        if hasattr(ffn_mod, "wi_0") and hasattr(ffn_mod, "wi_1") and hasattr(ffn_mod, "wo"):
            # Flan-T5 gated: wi_0 (gate), wi_1 (up), wo
            self.ffn_kind = "gated"

            source_wi_0 = ffn_mod.wi_0.weight.detach()    
            source_wi_1 = ffn_mod.wi_1.weight.detach()
            source_wo   = ffn_mod.wo.weight.detach()

            self.wi_0 = ColumnParallelLinear(source_wi_0, None, tp, gather_output=False)
            self.wi_1 = ColumnParallelLinear(source_wi_1, None, tp, gather_output=False)
            self.wo   = RowParallelLinear(source_wo, None, tp, input_is_sharded=True)

            self.act = lambda t: F.gelu(t, approximate="tanh")  
        elif hasattr(ffn_mod, "wi") and hasattr(ffn_mod, "wo"):
            # Classic T5
            self.ffn_kind = "relu"
            wi = ffn_mod.wi.weight.detach()
            wo = ffn_mod.wo.weight.detach()
            self.wi = ColumnParallelLinear(wi, None, tp, gather_output=False)
            self.wo = RowParallelLinear(wo, None, tp, input_is_sharded=True)

            self.act = nn.ReLU()
        else:
            raise RuntimeError(
                f"Unexpected FFN structure: {ffn_mod.__class__.__name__} "
                "(expected wi/wo or wi_0/wi_1/wo)."
            )
        

        self.dropout = nn.Dropout(dropout_p)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        return x.reshape(B, S, self.num_heads_local, self.head_dim)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, S, H, D = x.shape
        return x.reshape(B, S, H * D)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Self-attn (pre-LN)
        x = self.ln_attn(hidden_states)

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = self._split_heads(q).transpose(1, 2)
        k = self._split_heads(k).transpose(1, 2)
        v = self._split_heads(v).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1))

        # relative position bias
        if position_bias is not None:
            h_start = self.tp.rank * self.num_heads_local
            h_end = h_start + self.num_heads_local
            pos_bias_local = position_bias[:, h_start:h_end, :, :].to(dtype=scores.dtype, device=scores.device)
            scores = scores + pos_bias_local

        # mask
        if attention_mask is not None:
            if attention_mask.dim() == 2:
                mask = (1.0 - attention_mask[:, None, None, :].to(scores.dtype)) * torch.finfo(scores.dtype).min
            else:
                mask = attention_mask.to(scores.dtype)
            scores = scores + mask

        attn_probs = F.softmax(scores, dim=-1)
        attn_probs = F.dropout(attn_probs, p=self.attn_dropout_p, training=self.training)

        context = torch.matmul(attn_probs, v)
        context = context.transpose(1, 2)
        context = self._merge_heads(context)
        attn_out = self.o_proj(context)
        attn_out = self.dropout(attn_out)

        hidden_states = hidden_states + attn_out

        # FFN (pre-LN)
        y = self.ln_ffn(hidden_states)
        if self.ffn_kind == "relu":
            y = self.wi(y)
            y = self.act(y)
        else:
            up = self.wi_1(y)
            gate = self.wi_0(y)
            y = self.act(gate) * up

        y = self.wo(y)
        y = self.dropout(y)
        hidden_states = hidden_states + y
        return hidden_states


class T5EncoderTPWrapper(nn.Module):
    def __init__(self, model: AutoModelForSeq2SeqLM, tp: TPGroup):
        super().__init__()
        self.model = model
        self.encoder = model.get_encoder()
        self.config = model.config
        self.tp = tp
        self.tp_blocks = nn.ModuleList([
            T5EncoderBlockTP(self.encoder.block[i], config=self.config, tp=tp, dropout_p=self.encoder.dropout.p)
            for i in range(len(self.encoder.block))
        ])
    
    # inside T5EncoderTPWrapper
    def _compute_position_bias(self, seqlen: int, dtype: torch.dtype, device: torch.device):
        sa0 = self.encoder.block[0].layer[0].SelfAttention
        if getattr(sa0, "has_relative_attention_bias", False):
            try:
                pb = sa0.compute_bias(seqlen, seqlen, device=device, dtype=dtype)
            except TypeError:
                pb = sa0.compute_bias(seqlen, seqlen, device=device).to(dtype)
            return pb 
        return None

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
        return_dict: bool = True,
    ):
        # 1) embeddings
        if inputs_embeds is None:
            hidden_states = self.encoder.embed_tokens(input_ids)
        else:
            hidden_states = inputs_embeds
        hidden_states = self.encoder.dropout(hidden_states)

        # 2) compute RPB once and reuse for all blocks
        S = hidden_states.size(1)
        position_bias = self._compute_position_bias(S, hidden_states.dtype, hidden_states.device)

        # 3) run blocks (optionally collect hidden states, like HF)
        all_hidden_states = [] if output_hidden_states else None
        for block_tp in self.tp_blocks:
            if output_hidden_states:
                all_hidden_states.append(hidden_states)
            hidden_states = block_tp(
                hidden_states,
                attention_mask=attention_mask,
                position_bias=position_bias,
            )

        # 4) final layer norm + final dropout (HF does this)
        hidden_states = self.encoder.final_layer_norm(hidden_states)
        hidden_states = self.encoder.dropout(hidden_states)

        if output_hidden_states:
            all_hidden_states.append(hidden_states)

        if not return_dict:
            return (hidden_states,) if not output_hidden_states else (hidden_states, tuple(all_hidden_states))
        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=tuple(all_hidden_states) if output_hidden_states else None,
        )

# PP×TP hybrid 
class T5EncoderStageTPWrapper(nn.Module):
    
    def __init__(self, encoder: nn.Module, layer_start: int, layer_end: int, 
                 config, tp: _TPShim, is_first: bool, is_last: bool):
        super().__init__()

        from phase_aware_inference.distributed.tp.tp_wrapper.tp_encoder import T5EncoderBlockTP
        
        self.config = config
        self.tp = tp
        self.is_first = is_first
        self.is_last = is_last
        self.layer_start = layer_start
        self.layer_end = layer_end
        
        # Embedding only on first stage
        self.embed_tokens = encoder.embed_tokens if is_first else None
        self.dropout = encoder.dropout if is_first else None
        
        # TP blocks for this stage
        self.tp_blocks = nn.ModuleList([
            T5EncoderBlockTP(encoder.block[i], config=config, tp=tp, 
                           dropout_p=encoder.dropout.p)
            for i in range(layer_start, layer_end)
        ])
        
        # Final layer norm only on last stage
        self.final_layer_norm = encoder.final_layer_norm if is_last else None
    
    def _compute_position_bias(self, seqlen: int, dtype: torch.dtype, device: torch.device):
        if len(self.tp_blocks) == 0:
            return None
        sa0 = self.tp_blocks[0].model_attn
        if getattr(sa0, "has_relative_attention_bias", False):
            try:
                pb = sa0.compute_bias(seqlen, seqlen, device=device, dtype=dtype)
            except TypeError:
                pb = sa0.compute_bias(seqlen, seqlen, device=device).to(dtype)
            return pb
        return None
    
    @torch.inference_mode()
    def forward(self, input_ids: Optional[torch.Tensor], 
                hidden_states: Optional[torch.Tensor],
                attention_mask: Optional[torch.Tensor],
                position_bias: Optional[torch.Tensor] = None):
        # First stage: embed
        if self.is_first:
            assert input_ids is not None
            hidden = self.embed_tokens(input_ids)
            if self.dropout is not None:
                hidden = self.dropout(hidden)
        else:
            assert hidden_states is not None
            hidden = hidden_states
        
        # Compute position bias if needed (first stage or if not provided)
        if position_bias is None and self.is_first:
            S = hidden.size(1)
            position_bias = self._compute_position_bias(S, hidden.dtype, hidden.device)
        
        # Run TP blocks
        for block_tp in self.tp_blocks:
            hidden = block_tp(
                hidden_states=hidden,
                attention_mask=attention_mask,
                position_bias=position_bias,
            )
        
        # Last stage: final layer norm
        if self.is_last and self.final_layer_norm is not None:
            hidden = self.final_layer_norm(hidden)
            if self.dropout is not None:
                hidden = self.dropout(hidden)
        
        return hidden, position_bias