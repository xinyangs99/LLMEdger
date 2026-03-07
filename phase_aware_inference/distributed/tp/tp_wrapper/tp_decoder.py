from typing import Optional, Tuple, List, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSeq2SeqLM
from phase_aware_inference.distributed.tp.tp_layers import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from phase_aware_inference.distributed.tp.tp_utils import TPGroup
from phase_aware_inference.distributed.tp.tp_wrapper.tpshim import _TPShim


__all__ = ["T5DecoderBlockTP", "T5DecoderTPWrapper"]


class _KVCache:
    def __init__(self):
        self.k_self: Optional[torch.Tensor] = None 
        self.v_self: Optional[torch.Tensor] = None 


class T5DecoderBlockTP(nn.Module):
    def __init__(self, hf_block: nn.Module, config, tp: TPGroup, dropout_p: float):
        super().__init__()
        self.tp = tp
        self.config = config

        n_heads = config.num_heads
        d_kv = config.d_kv
        assert n_heads % int(tp.world_size) == 0, \
            f"num_heads={n_heads} must be divisible by TP={tp.world_size}"

        self.num_heads_total = n_heads
        self.num_heads_local = n_heads // tp.world_size
        self.head_dim = d_kv

        # --- Norms (pre-LN T5) ---
        self.ln_self = hf_block.layer[0].layer_norm
        self.ln_cross = hf_block.layer[1].layer_norm
        self.ln_ff = hf_block.layer[2].layer_norm

        # --- Self-attn ---
        self_sa = hf_block.layer[0].SelfAttention
        self.self_attn_mod = self_sa 
        self_wq = self_sa.q.weight.detach()
        self_wk = self_sa.k.weight.detach()
        self_wv = self_sa.v.weight.detach()
        self_wo = self_sa.o.weight.detach()
        self.q_self = ColumnParallelLinear(self_wq, None, tp, gather_output=False)
        self.k_self = ColumnParallelLinear(self_wk, None, tp, gather_output=False)
        self.v_self = ColumnParallelLinear(self_wv, None, tp, gather_output=False)
        self.o_self = RowParallelLinear(self_wo, None, tp, input_is_sharded=True)
        self.self_dropout_p = getattr(self_sa, "dropout", dropout_p)

        # --- Cross-attn ---
        cross = hf_block.layer[1].EncDecAttention
        self.cross_attn_mod = cross
        corss_wq = cross.q.weight.detach()
        corss_wk = cross.k.weight.detach()
        corss_wv = cross.v.weight.detach()
        corss_wo = cross.o.weight.detach()
        self.q_cross = ColumnParallelLinear(corss_wq, None, tp, gather_output=False)
        self.k_cross = ColumnParallelLinear(corss_wk, None, tp, gather_output=False)
        self.v_cross = ColumnParallelLinear(corss_wv, None, tp, gather_output=False)
        self.o_cross = RowParallelLinear(corss_wo, None, tp, input_is_sharded=True)
        self.cross_dropout_p = getattr(cross, "dropout", dropout_p)

        # --- FFN ---
        ffn_container = hf_block.layer[2]
        ffn_mod = None
        for _, m in ffn_container.named_children():
            if isinstance(m, nn.Module):
                ffn_mod = m
                break
        if ffn_mod is None:
            raise RuntimeError("Could not locate FFN module in decoder block.")

        if hasattr(ffn_mod, "wi_0") and hasattr(ffn_mod, "wi_1") and hasattr(ffn_mod, "wo"):
            self.ffn_kind = "gated"
            source_wi_0 = ffn_mod.wi_0.weight.detach()   
            source_wi_1 = ffn_mod.wi_1.weight.detach()
            source_wo   = ffn_mod.wo.weight.detach()
            self.wi_0 = ColumnParallelLinear(source_wi_0, None, tp, gather_output=False)
            self.wi_1 = ColumnParallelLinear(source_wi_1, None, tp, gather_output=False)
            self.wo   = RowParallelLinear(source_wo, None, tp, input_is_sharded=True)
            self.act  = lambda t: F.gelu(t, approximate="tanh")
        elif hasattr(ffn_mod, "wi") and hasattr(ffn_mod, "wo"):
            self.ffn_kind = "relu"
            wi = ffn_mod.wi.weight.detach()
            wo = ffn_mod.wo.weight.detach()
            self.wi = ColumnParallelLinear(wi, None, tp, gather_output=False)
            self.wo = RowParallelLinear(wo,   None, tp, input_is_sharded=True)
            self.act = nn.ReLU()
        else:
            raise RuntimeError("Unexpected FFN structure in decoder block.")

        self.dropout = nn.Dropout(dropout_p)

        self.k_enc_static: Optional[torch.Tensor] = None 
        self.v_enc_static: Optional[torch.Tensor] = None  

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        return x.reshape(B, T, self.num_heads_local, self.head_dim)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, T, H, D = x.shape
        return x.reshape(B, T, H * D)

    @staticmethod
    def _slice_bias_for_rank(bias: Optional[torch.Tensor], h_local: int, rank: int) -> Optional[torch.Tensor]:
        if bias is None:
            return None
        h_start = rank * h_local
        h_end = h_start + h_local
        return bias[:, h_start:h_end, :, :]

    def set_cross_kv(self, encoder_hidden_states: torch.Tensor):
        # We do not LN here; T5 cross-attn is pre-LN on decoder side.
        k = self.k_cross(encoder_hidden_states) 
        v = self.v_cross(encoder_hidden_states)
        k = self._split_heads(k).transpose(1, 2)  
        v = self._split_heads(v).transpose(1, 2)
        self.k_enc_static = k
        self.v_enc_static = v

    def forward_step(
        self,
        hidden_states_prev: torch.Tensor,       
        new_token_embed: torch.Tensor,           
        self_bias: Optional[torch.Tensor],       
        cross_bias: Optional[torch.Tensor],     
        self_cache: _KVCache,                     
        enc_attn_mask: Optional[torch.Tensor],   
        rank: int,
    ) -> torch.Tensor:
        assert self.k_enc_static is not None and self.v_enc_static is not None, \
            "set_cross_kv() must be called before forward_step()"

        # ----- Self-attn (pre-LN, causal) -----
        x = self.ln_self(new_token_embed)  

        q = self.q_self(x) 
        k = self.k_self(x)
        v = self.v_self(x)

        q = self._split_heads(q).transpose(1, 2)
        k = self._split_heads(k).transpose(1, 2)
        v = self._split_heads(v).transpose(1, 2)

        # Append to cache
        if self_cache.k_self is None:
            self_cache.k_self = k 
            self_cache.v_self = v
        else:
            self_cache.k_self = torch.cat([self_cache.k_self, k], dim=2)
            self_cache.v_self = torch.cat([self_cache.v_self, v], dim=2)

        k_all = self_cache.k_self 
        v_all = self_cache.v_self

        # Compute scores: [B,H_l,1,T]
        scores = torch.einsum("bhqd,bhkd->bhqk", q, k_all)
        bias_local = self._slice_bias_for_rank(self_bias, self.num_heads_local, rank)

        # Add position bias to scores
        if bias_local is not None:
            scores = scores + bias_local[:, :, -1:, :].to(dtype=scores.dtype, device=scores.device)

        # Causal mask (auto-masked by the "last query position vs all cached key positions" shape)
        attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
        attn = F.dropout(attn, p=self.self_dropout_p, training=self.training)

        out = torch.einsum("bhqk,bhkd->bhqd", attn, v_all)  
        out = out.transpose(1, 2)  
        out = self._merge_heads(out)  
        out = self.o_self(out) 
        out = self.dropout(out)

        residual = new_token_embed + out

        # ----- Cross-attn (pre-LN) -----
        x2 = self.ln_cross(residual)
        q2 = self.q_cross(x2)
        q2 = self._split_heads(q2).transpose(1, 2) 

        scores2 = torch.einsum("bhqd,bhkd->bhqk", q2, self.k_enc_static)

        # Slice cross_bias for this rank's heads
        cross_bias_local = self._slice_bias_for_rank(cross_bias, self.num_heads_local, rank)
        if cross_bias_local is not None:
            scores2 = scores2 + cross_bias_local[:, :, -1:, :].to(dtype=scores2.dtype, device=scores2.device)

        # Encoder attention mask
        if enc_attn_mask is not None:
            ext_mask = (1.0 - enc_attn_mask[:, None, None, :].to(scores2.dtype)) * torch.finfo(scores2.dtype).min
            scores2 = scores2 + ext_mask

        attn2 = F.softmax(scores2.float(), dim=-1).to(q2.dtype)
        attn2 = F.dropout(attn2, p=self.cross_dropout_p, training=self.training)

        out2 = torch.einsum("bhqk,bhkd->bhqd", attn2, self.v_enc_static)
        out2 = out2.transpose(1, 2)
        out2 = self._merge_heads(out2)
        out2 = self.o_cross(out2)
        out2 = self.dropout(out2)

        residual2 = residual + out2

        # ----- FFN (pre-LN) -----
        x3 = self.ln_ff(residual2)
        if self.ffn_kind == "gated":
            h = self.act(self.wi_0(x3)) * self.wi_1(x3)
            h = self.dropout(h)
            y = self.wo(h)
        else:
            h = self.act(self.wi(x3))
            h = self.dropout(h)
            y = self.wo(h)
        y = self.dropout(y)

        out3 = residual2 + y
        return out3


class T5DecoderTPWrapper(nn.Module):
    def __init__(self, hf_model, tp: TPGroup):
        super().__init__()
        config = hf_model.config
        self.config = config
        self.tp = tp

        # Shared embedding
        self.shared = hf_model.shared

        # Original decoder
        self.decoder = hf_model.decoder

        # Wrap blocks
        dropout_p = self.decoder.dropout.p if hasattr(self.decoder.dropout, "p") else 0.1
        self.blocks = nn.ModuleList([
            T5DecoderBlockTP(blk, config=config, tp=tp, dropout_p=dropout_p)
            for blk in self.decoder.block
        ])

        # KV caches for each block
        self.caches: List[_KVCache] = [_KVCache() for _ in range(len(self.blocks))]
        self._enc_len: Optional[int] = None

    def prepare_cross_kv(self, encoder_hidden_states: torch.Tensor):
        for blk in self.blocks:
            blk.set_cross_kv(encoder_hidden_states)
        self._enc_len = encoder_hidden_states.size(1)

    def _compute_self_bias(self, q_len: int, dtype, device) -> Optional[torch.Tensor]:
        if len(self.blocks) == 0:
            return None
        attn_mod = self.blocks[0].self_attn_mod
        if getattr(attn_mod, "has_relative_attention_bias", False):
            try:
                return attn_mod.compute_bias(q_len, q_len, device=device, dtype=dtype)
            except TypeError:
                return attn_mod.compute_bias(q_len, q_len, device=device).to(dtype)
        return None

    def _compute_cross_bias(self, q_len: int, kv_len: int, dtype, device) -> Optional[torch.Tensor]:
        if len(self.blocks) == 0:
            return None
        attn_mod = self.blocks[0].cross_attn_mod
        if getattr(attn_mod, "has_relative_attention_bias", False):
            try:
                return attn_mod.compute_bias(q_len, kv_len, device=device, dtype=dtype)
            except TypeError:
                return attn_mod.compute_bias(q_len, kv_len, device=device).to(dtype)
        return None


    @torch.no_grad()
    def forward_step(self, cur_input_ids, encoder_hidden_states, enc_attn_mask):
        device = cur_input_ids.device
        dtype = self.shared.weight.dtype

        # Ensure cross K/V precomputed
        if self._enc_len is None or self._enc_len != encoder_hidden_states.size(1):
            self.prepare_cross_kv(encoder_hidden_states)

        B, t = cur_input_ids.shape
        t_next = t + 1  

        new_embed = self.shared(cur_input_ids[:, -1:])     
        new_embed = self.decoder.dropout(new_embed)

        # Compute biases 
        self_bias  = self._compute_self_bias(q_len=t_next, dtype=dtype, device=device)           
        cross_bias = self._compute_cross_bias(q_len=t_next, kv_len=self._enc_len, dtype=dtype, device=device)

        last_hidden = torch.zeros(B, 1, self.config.d_model, dtype=dtype, device=device)

        for i, blk in enumerate(self.blocks):
            last_hidden = blk.forward_step(
                hidden_states_prev=last_hidden,
                new_token_embed=new_embed,
                self_bias=self_bias,         
                cross_bias=cross_bias,       
                self_cache=self.caches[i],
                enc_attn_mask=enc_attn_mask,
                rank=int(self.tp.rank),
            )
            new_embed = last_hidden

        last_hidden = self.decoder.final_layer_norm(last_hidden)
        last_hidden = self.decoder.dropout(last_hidden)
        return last_hidden


class T5DecoderStageTPWrapper(nn.Module):
    def __init__(self, decoder: nn.Module, layer_start: int, layer_end: int,
                 config, tp: _TPShim, is_first: bool, is_last: bool):
        super().__init__()
        
        from phase_aware_inference.distributed.tp.tp_wrapper.tp_decoder import T5DecoderBlockTP, _KVCache
        
        self.config = config
        self.tp = tp
        self.is_first = is_first
        self.is_last = is_last
        self.layer_start = layer_start
        self.layer_end = layer_end
        
        # Embedding only on first stage
        self.embed_tokens = decoder.embed_tokens if is_first else None
        self.dropout = decoder.dropout
        
        # TP blocks for this stage
        self.tp_blocks = nn.ModuleList([
            T5DecoderBlockTP(decoder.block[i], config=config, tp=tp,
                           dropout_p=decoder.dropout.p)
            for i in range(layer_start, layer_end)
        ])
        
        # Final layer norm only on last stage
        self.final_layer_norm = decoder.final_layer_norm if is_last else None
        
        # KV caches per block
        self.caches: List[Any] = [_KVCache() for _ in range(len(self.tp_blocks))]
        self._enc_len: Optional[int] = None
    
    def _compute_self_bias(self, q_len: int, dtype, device) -> Optional[torch.Tensor]:
        """Compute self-attention bias using first block."""
        if len(self.tp_blocks) == 0:
            return None
        attn_mod = self.tp_blocks[0].self_attn_mod
        if getattr(attn_mod, "has_relative_attention_bias", False):
            try:
                return attn_mod.compute_bias(q_len, q_len, device=device, dtype=dtype)
            except TypeError:
                return attn_mod.compute_bias(q_len, q_len, device=device).to(dtype)
        return None
    
    def _compute_cross_bias(self, q_len: int, kv_len: int, dtype, device) -> Optional[torch.Tensor]:
        """Compute cross-attention bias using first block."""
        if len(self.tp_blocks) == 0:
            return None
        attn_mod = self.tp_blocks[0].cross_attn_mod
        if getattr(attn_mod, "has_relative_attention_bias", False):
            try:
                return attn_mod.compute_bias(q_len, kv_len, device=device, dtype=dtype)
            except TypeError:
                return attn_mod.compute_bias(q_len, kv_len, device=device).to(dtype)
        return None
    
    def prepare_cross_kv(self, encoder_hidden_states: torch.Tensor):
        """Precompute cross-attention K/V for all blocks in this stage."""
        for blk in self.tp_blocks:
            blk.set_cross_kv(encoder_hidden_states)
        self._enc_len = encoder_hidden_states.size(1)
    
    @torch.inference_mode()
    def forward_step(
        self,
        cur_input_ids: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        enc_attn_mask: Optional[torch.Tensor],
        hidden_states_in: Optional[torch.Tensor] = None,
        position_bias_in: Optional[torch.Tensor] = None, 
    ):
    
        device = cur_input_ids.device
        dtype = (
            self.embed_tokens.weight.dtype
            if self.embed_tokens is not None
            else encoder_hidden_states.dtype
        )

        # Prepare cross K/V once per new encoder length
        if self._enc_len is None or self._enc_len != encoder_hidden_states.size(1):
            self.prepare_cross_kv(encoder_hidden_states)

        B, t = cur_input_ids.shape
        t_next = t + 1  

        if self.is_first:
            # First PP stage 
            new_embed = self.embed_tokens(cur_input_ids[:, -1:])  
            new_embed = self.dropout(new_embed)
        else:
            # Later PP stages 
            assert hidden_states_in is not None, "hidden_states_in must be provided for non-first PP stages"
            new_embed = hidden_states_in  

        if position_bias_in is not None:
            self_bias = position_bias_in  
        else:
            self_bias = self._compute_self_bias(q_len=t_next, dtype=dtype, device=device)

        # Cross-attn bias
        cross_bias = self._compute_cross_bias(
            q_len=t_next, kv_len=self._enc_len, dtype=dtype, device=device
        )

        last_hidden = torch.zeros(B, 1, self.config.d_model, dtype=dtype, device=device)
        for i, blk in enumerate(self.tp_blocks):
            last_hidden = blk.forward_step(
                hidden_states_prev=last_hidden,
                new_token_embed=new_embed,
                self_bias=self_bias,
                cross_bias=cross_bias,
                self_cache=self.caches[i],
                enc_attn_mask=enc_attn_mask,
                rank=int(self.tp.rank),
            )
            new_embed = last_hidden

        # ---- Final norm/dropout 
        if self.is_last and self.final_layer_norm is not None:
            last_hidden = self.final_layer_norm(last_hidden)
            last_hidden = self.dropout(last_hidden)

        return last_hidden