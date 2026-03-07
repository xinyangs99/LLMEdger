from __future__ import annotations
from typing import Optional, Tuple, List, Dict, Any
import os, sys, time, gc
from datetime import timedelta
import torch
import torch.nn as nn
import torch.distributed as dist
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from phase_aware_inference.distributed.tp.tp_wrapper.tpshim import _TPShim

# PP wrappers
from phase_aware_inference.distributed.pp.pp_layers import (
    partition_layers,
    T5EncoderStage,
    T5DecoderStage,
)

# TP wrappers 
from phase_aware_inference.distributed.tp.tp_wrapper.tp_encoder import T5EncoderTPWrapper, T5EncoderStageTPWrapper
from phase_aware_inference.distributed.tp.tp_wrapper.tp_decoder import T5DecoderTPWrapper, T5DecoderStageTPWrapper

# TP timing 
from phase_aware_inference.distributed.tp.tp_layers import (
    reset_global_tp_timers,
    get_global_tp_timers,
)

# Dist init 
from phase_aware_inference.distributed.pp.pp_utils import ensure_dist_initialized as _ensure_dist

# Wrapper Caching
_MODEL_SINGLETON = None
_ENCODER_WRAPPER_CACHE = {} 
_DECODER_WRAPPER_CACHE = {} 
_ENCODER_STAGE_TP_CACHE = {} 
_DECODER_STAGE_TP_CACHE = {}  

def get_or_build_encoder_wrapper(model: AutoModelForSeq2SeqLM, tp_group, tp_idx: int, tp_size: int):
    global _ENCODER_WRAPPER_CACHE
    cache_key = (tp_size, tp_idx)
    
    if cache_key in _ENCODER_WRAPPER_CACHE:
        return _ENCODER_WRAPPER_CACHE[cache_key]
    
    # Create TP wrapper 
    tp = _TPShim(tp_group, tp_idx, tp_size)
    enc = T5EncoderTPWrapper(model, tp).eval()
    
    _ENCODER_WRAPPER_CACHE[cache_key] = enc
    return enc


def get_or_build_encoder_stage_tp_wrapper(
    model, s: int, e: int, is_first: bool, is_last: bool,
    tp_group, tp_idx: int, tp_size: int
):
    global _ENCODER_STAGE_TP_CACHE
    
    cache_key = (s, e, is_first, is_last, tp_size, tp_idx)
    
    if cache_key in _ENCODER_STAGE_TP_CACHE:
        return _ENCODER_STAGE_TP_CACHE[cache_key]
    
    # Create TP wrapper
    tp = _TPShim(tp_group, tp_idx, tp_size)
    enc_stage_tp = T5EncoderStageTPWrapper(
        model.encoder, s, e, model.config, tp,
        is_first=is_first, is_last=is_last
    ).eval()
    
    _ENCODER_STAGE_TP_CACHE[cache_key] = enc_stage_tp
    return enc_stage_tp


def get_or_build_decoder_wrapper(model: AutoModelForSeq2SeqLM, tp_group, tp_idx: int, tp_size: int):
    global _DECODER_WRAPPER_CACHE
    
    cache_key = (tp_size, tp_idx)
    
    if cache_key in _DECODER_WRAPPER_CACHE:
        # reset KV caches between runs
        wrapper = _DECODER_WRAPPER_CACHE[cache_key]
        for cache in wrapper.caches:
            cache.k_self = None
            cache.v_self = None
        return wrapper
    
    tp = _TPShim(tp_group, tp_idx, tp_size)
    dec = T5DecoderTPWrapper(model, tp).eval()
    
    _DECODER_WRAPPER_CACHE[cache_key] = dec
    return dec


def get_or_build_decoder_stage_tp_wrapper(
    model, s: int, e: int, is_first: bool, is_last: bool,
    tp_group, tp_idx: int, tp_size: int
):
    global _DECODER_STAGE_TP_CACHE
    
    cache_key = (s, e, is_first, is_last, tp_size, tp_idx)
    
    if cache_key in _DECODER_STAGE_TP_CACHE:
        # reset KV caches between runs 
        wrapper = _DECODER_STAGE_TP_CACHE[cache_key]
        for cache in wrapper.caches:
            cache.k_self = None
            cache.v_self = None
        return wrapper
    
    # Create TP wrapper 
    tp = _TPShim(tp_group, tp_idx, tp_size)
    dec_stage_tp = T5DecoderStageTPWrapper(
        model.decoder, s, e, model.config, tp,
        is_first=is_first, is_last=is_last
    ).eval()
    
    _DECODER_STAGE_TP_CACHE[cache_key] = dec_stage_tp
    return dec_stage_tp


def clear_wrapper_caches():
    global _ENCODER_WRAPPER_CACHE, _DECODER_WRAPPER_CACHE
    global _ENCODER_STAGE_TP_CACHE, _DECODER_STAGE_TP_CACHE
    
    _ENCODER_WRAPPER_CACHE.clear()
    _DECODER_WRAPPER_CACHE.clear()
    _ENCODER_STAGE_TP_CACHE.clear()
    _DECODER_STAGE_TP_CACHE.clear()
    
    if dist.is_initialized() and dist.get_rank() == 0:
        print("[LLMEdger] Cleared all TP wrapper caches", flush=True)


def clear_all_caches():
    global _MODEL_SINGLETON
    clear_wrapper_caches()
    _MODEL_SINGLETON = None
    if dist.is_initialized() and dist.get_rank() == 0:
        print("[LLMEdger] Cleared model and all wrapper caches", flush=True)



# Topology & Role Classes
class FlexibleHybridRole:
    
    def __init__(
        self,
        phase: str,
        pp_stages: int,
        pp_idx: int,
        tp_degree: int,
        tp_idx: int,
        global_rank: int,
        phase_base: int,
        stage_base: int,
        stage_tp_list: List[int],
        tp_group: Optional[dist.ProcessGroup] = None,
        pp_group: Optional[dist.ProcessGroup] = None,
        phase_group: Optional[dist.ProcessGroup] = None,
    ):
        self.phase = phase
        self.pp = pp_stages
        self.pp_idx = pp_idx
        self.tp = tp_degree
        self.tp_idx = tp_idx
        self.global_rank = global_rank
        self.phase_base = phase_base
        self.stage_base = stage_base
        self.stage_tp_list = stage_tp_list
        self.tp_group = tp_group
        self.pp_group = pp_group
        self.phase_group = phase_group
    
    @property
    def is_stage_master(self) -> bool:
        # is the first rank in its stage 
        return self.tp_idx == 0
    
    def stage_master_rank(self) -> int:
        # global rank of the stage master 
        return self.stage_base
    
    def prev_stage_master_rank(self) -> Optional[int]:
        # global rank of the previous stage's master
        if self.pp_idx == 0:
            return None
        prev_offset = sum(self.stage_tp_list[:self.pp_idx - 1])
        return self.phase_base + prev_offset
    
    def next_stage_master_rank(self) -> Optional[int]:
        #global rank of the next stage's master
        if self.pp_idx >= self.pp - 1:
            return None
        next_offset = sum(self.stage_tp_list[:self.pp_idx + 1])
        return self.phase_base + next_offset
    
    def __repr__(self):
        return (f"FlexibleHybridRole(phase={self.phase}, pp_idx={self.pp_idx}/{self.pp}, "
                f"tp_idx={self.tp_idx}/{self.tp}, global_rank={self.global_rank})")


class FlexibleTopo:

    def __init__(self, enc_schedule, dec_schedule):
        # gets the schedule
        self.enc_schedule = enc_schedule
        self.dec_schedule = dec_schedule
        
        self.enc_world = enc_schedule.world_size
        self.dec_world = dec_schedule.world_size
        self.total_world = self.enc_world + self.dec_world
        
        # extract TP lists
        self.enc_tp_list = enc_schedule.get_tp_list()
        self.dec_tp_list = dec_schedule.get_tp_list()
        
        self.enc_pp = enc_schedule.pp_stages
        self.dec_pp = dec_schedule.pp_stages


def build_flexible_hybrid_role(
    rank: int,
    world_size: int,
    topo: FlexibleTopo,
) -> FlexibleHybridRole:
    # create all process groups collectively
    enc_tp_groups = {}  
    dec_tp_groups = {}  
    enc_phase_group = None
    dec_phase_group = None
    
    if dist.is_initialized():
        # encoder TP groups
        offset = 0
        for pp_idx, tp_deg in enumerate(topo.enc_tp_list):
            stage_ranks = list(range(offset, offset + tp_deg))
            # All ranks call new_group, but only those in stage_ranks will use it
            group = dist.new_group(ranks=stage_ranks)
            enc_tp_groups[pp_idx] = group
            offset += tp_deg
        
        # decoder TP groups 
        offset = topo.enc_world
        for pp_idx, tp_deg in enumerate(topo.dec_tp_list):
            stage_ranks = list(range(offset, offset + tp_deg))
            # All ranks call new_group, but only those in stage_ranks will use it
            group = dist.new_group(ranks=stage_ranks)
            dec_tp_groups[pp_idx] = group
            offset += tp_deg
        
        # encoder PP group 
        if topo.enc_pp > 0:
            enc_pp_ranks = []
            offset = 0
            for tp_deg in topo.enc_tp_list:
                enc_pp_ranks.append(offset)  
                offset += tp_deg
            enc_pp_group = dist.new_group(ranks=enc_pp_ranks)
        
        # decoder PP group 
        if topo.dec_pp > 0:
            dec_pp_ranks = []
            offset = topo.enc_world
            for tp_deg in topo.dec_tp_list:
                dec_pp_ranks.append(offset)  
                offset += tp_deg
            dec_pp_group = dist.new_group(ranks=dec_pp_ranks)
        
        # --- Create phase groups ---
        if topo.enc_world > 0:
            enc_phase_ranks = list(range(0, topo.enc_world))
            enc_phase_group = dist.new_group(ranks=enc_phase_ranks)
        
        if topo.dec_world > 0:
            dec_phase_ranks = list(range(topo.enc_world, topo.enc_world + topo.dec_world))
            dec_phase_group = dist.new_group(ranks=dec_phase_ranks)
    
    # determine this rank's role and retrieve its groups
    if rank < topo.enc_world:
        # This is an encoder rank
        phase = "enc"
        phase_base = 0
        pp_stages = topo.enc_pp
        stage_tp_list = topo.enc_tp_list
        phase_offset = rank
        phase_group = enc_phase_group
        
    
        cumulative = 0
        pp_idx = 0
        stage_base = phase_base
        tp_degree = stage_tp_list[0]
        
        for idx, tp_deg in enumerate(stage_tp_list):
            if phase_offset < cumulative + tp_deg:
                pp_idx = idx
                tp_degree = tp_deg
                stage_base = phase_base + cumulative
                break
            cumulative += tp_deg
        

        tp_idx = phase_offset - (stage_base - phase_base)
        tp_group = enc_tp_groups.get(pp_idx, None)
        pp_group = enc_pp_group if tp_idx == 0 else None
        
    else:
        # This is a decoder rank
        phase = "dec"
        phase_base = topo.enc_world
        pp_stages = topo.dec_pp
        stage_tp_list = topo.dec_tp_list
        phase_offset = rank - topo.enc_world
        phase_group = dec_phase_group
        
        cumulative = 0
        pp_idx = 0
        stage_base = phase_base
        tp_degree = stage_tp_list[0]
        
        for idx, tp_deg in enumerate(stage_tp_list):
            if phase_offset < cumulative + tp_deg:
                pp_idx = idx
                tp_degree = tp_deg
                stage_base = phase_base + cumulative
                break
            cumulative += tp_deg
        

        tp_idx = phase_offset - (stage_base - phase_base)
        tp_group = dec_tp_groups.get(pp_idx, None)
        pp_group = dec_pp_group if tp_idx == 0 else None
    
    return FlexibleHybridRole(
        phase=phase,
        pp_stages=pp_stages,
        pp_idx=pp_idx,
        tp_degree=tp_degree,
        tp_idx=tp_idx,
        global_rank=rank,
        phase_base=phase_base,
        stage_base=stage_base,
        stage_tp_list=stage_tp_list,
        tp_group=tp_group,
        pp_group=pp_group,
        phase_group=phase_group,
    )

# PP Communication Helpers
def pp_send_to_next_stage(
    hidden: torch.Tensor,
    role: FlexibleHybridRole,
    tag_base: int = 1000,
    with_pos_bias: Optional[torch.Tensor] = None,
):
    next_master = role.next_stage_master_rank()
    if next_master is None:
        return
    
    device = hidden.device
    shp = torch.tensor(list(hidden.shape), dtype=torch.int64, device=device)
    dist.send(shp, dst=next_master, tag=tag_base)
    dist.send(hidden.contiguous(), dst=next_master, tag=tag_base + 1)
    
    if with_pos_bias is not None:
        flag = torch.tensor([1], dtype=torch.int64, device=device)
        dist.send(flag, dst=next_master, tag=tag_base + 2)
        pbshp = torch.tensor(list(with_pos_bias.shape), dtype=torch.int64, device=device)
        dist.send(pbshp, dst=next_master, tag=tag_base + 3)
        dist.send(with_pos_bias.contiguous(), dst=next_master, tag=tag_base + 4)
    else:
        flag = torch.tensor([0], dtype=torch.int64, device=device)
        dist.send(flag, dst=next_master, tag=tag_base + 2)


def pp_recv_from_prev_stage(
    role: FlexibleHybridRole,
    tag_base: int = 1000,
    dtype: torch.dtype = torch.float32,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    prev_master = role.prev_stage_master_rank()
    if prev_master is None:
        raise RuntimeError("Cannot receive from prev stage: this is the first stage")
    
    # Receive hidden states
    shp = torch.empty(3, dtype=torch.int64, device=device)
    dist.recv(shp, src=prev_master, tag=tag_base)
    B, S, D = map(int, shp.tolist())
    hidden = torch.empty(B, S, D, dtype=dtype, device=device)
    dist.recv(hidden, src=prev_master, tag=tag_base + 1)
    
    # Receive position bias flag
    flag = torch.empty(1, dtype=torch.int64, device=device)
    dist.recv(flag, src=prev_master, tag=tag_base + 2)
    
    pos_bias = None
    if int(flag.item()) == 1:
        pbshp = torch.empty(4, dtype=torch.int64, device=device)
        dist.recv(pbshp, src=prev_master, tag=tag_base + 3)
        H, A, T1, T2 = map(int, pbshp.tolist())
        pos_bias = torch.empty(H, A, T1, T2, dtype=dtype, device=device)
        dist.recv(pos_bias, src=prev_master, tag=tag_base + 4)
    
    return hidden, pos_bias



# encoder stage forward 
@torch.inference_mode()
def _encoder_stage_forward(
    model: AutoModelForSeq2SeqLM,
    role: FlexibleHybridRole,
    input_ids: Optional[torch.Tensor],    
    attn_bool: Optional[torch.Tensor],    
    hidden_in: Optional[torch.Tensor],    
    pos_bias_in: Optional[torch.Tensor],   
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    num_e = len(model.encoder.block)
    s, e = partition_layers(num_e, role.pp, role.pp_idx)
    is_first = (role.pp_idx == 0)
    is_last  = (role.pp_idx == role.pp - 1)

    enc_stage = T5EncoderStage(
        model.encoder, s, e, is_first_stage=is_first, is_last_stage=is_last
    ) if s < e else None

    if role.tp > 1 and role.pp == 1:
        # Use cached wrapper
        enc_tp = get_or_build_encoder_wrapper(model, role.tp_group, role.tp_idx, role.tp)
        
        out: Any = enc_tp.forward(
            input_ids=(input_ids if input_ids is not None else None),
            attention_mask=(attn_bool if attn_bool is not None else None),
            return_dict=True,
        )
        hidden = getattr(out, "last_hidden_state", None)
        if hidden is None and isinstance(out, dict):
            hidden = out.get("last_hidden_state", None)
        if hidden is None:
            raise RuntimeError("[hybrid][encoder] TP wrapper did not return last_hidden_state")

        # Gather on TP master
        tp = _TPShim(role.tp_group, role.tp_idx, role.tp)
        d_model = getattr(model.config, "d_model", hidden.size(-1))
        D = hidden.size(-1)
        if role.tp_group is not None and (D * role.tp == d_model):
            if role.is_stage_master:
                hidden_full = tp.all_gather_cat_lastdim_on_master(hidden, expect_full_dim=d_model)
                hidden = hidden_full
            else:
                _ = tp.all_gather_cat_lastdim_on_master(hidden, expect_full_dim=d_model)
        elif D != d_model and role.is_stage_master:
            print("enc_dim_warn", f"[hybrid][encoder] unexpected feature dim {D} (d_model={d_model}).")

        return hidden, None


    if role.tp > 1 and role.pp > 1 and enc_stage is not None:
        # Use cached stage wrapper
        enc_stage_tp = get_or_build_encoder_stage_tp_wrapper(
            model, s, e, is_first, is_last, role.tp_group, role.tp_idx, role.tp
        )
        
        device = next(model.parameters()).device
        
        hidden, pos_bias = enc_stage_tp(
            input_ids=(input_ids.to(device) if (is_first and input_ids is not None) else None),
            hidden_states=(None if is_first else hidden_in.to(device) if hidden_in is not None else None),
            attention_mask=(attn_bool.to(device) if attn_bool is not None else None),
            position_bias=(pos_bias_in if not is_first else None),
        )
        
        # Gather full hidden states on TP master for PP handoff
        tp = _TPShim(role.tp_group, role.tp_idx, role.tp)
        d_model = getattr(model.config, "d_model", hidden.size(-1))
        D = hidden.size(-1)
        if role.tp_group is not None and (D * role.tp == d_model):
            if role.is_stage_master:
                hidden_full = tp.all_gather_cat_lastdim_on_master(hidden, expect_full_dim=d_model)
                hidden = hidden_full
            else:
                _ = tp.all_gather_cat_lastdim_on_master(hidden, expect_full_dim=d_model)
        
        return hidden, pos_bias

    if enc_stage is None:
        hidden, pos_bias = hidden_in, pos_bias_in
    else:
        if role.is_stage_master:
            device = next(model.parameters()).device
            hidden, pos_bias = enc_stage(
                input_ids=(input_ids.to(device) if (is_first and input_ids is not None) else None),
                hidden_states=(None if is_first else hidden_in.to(device) if hidden_in is not None else None),
                attention_mask=(attn_bool.to(device) if attn_bool is not None else None),
                position_bias_in=(pos_bias_in if (not is_first) else None),
            )
        else:
            hidden, pos_bias = None, None

        if role.tp > 1 and role.tp_group is not None:
            # Broadcast hidden
            if role.is_stage_master:
                shp = torch.tensor(list(hidden.shape), dtype=torch.int64, device=hidden.device)
            else:
                shp = torch.empty(3, dtype=torch.int64, device=next(model.parameters()).device)
            dist.broadcast(shp, src=role.stage_master_rank(), group=role.tp_group)
            B, Sprev, D = map(int, shp.tolist())
            if not role.is_stage_master:
                hidden = torch.empty(B, Sprev, D, dtype=next(model.parameters()).dtype, device=next(model.parameters()).device)
            dist.broadcast(hidden, src=role.stage_master_rank(), group=role.tp_group)

            # Broadcast pos_bias (optional)
            flag = (torch.tensor([1 if pos_bias is not None else 0], dtype=torch.int64, device=hidden.device)
                    if role.is_stage_master else torch.empty(1, dtype=torch.int64, device=hidden.device))
            dist.broadcast(flag, src=role.stage_master_rank(), group=role.tp_group)
            if int(flag.item()) == 1:
                if role.is_stage_master:
                    pbshp = torch.tensor(list(pos_bias.shape), dtype=torch.int64, device=hidden.device)
                else:
                    pbshp = torch.empty(4, dtype=torch.int64, device=hidden.device)
                dist.broadcast(pbshp, src=role.stage_master_rank(), group=role.tp_group)
                H, A, T1, T2 = map(int, pbshp.tolist())
                if not role.is_stage_master:
                    pos_bias = torch.empty(H, A, T1, T2, dtype=hidden.dtype, device=hidden.device)
                dist.broadcast(pos_bias, src=role.stage_master_rank(), group=role.tp_group)
            else:
                pos_bias = None

    return hidden, pos_bias


# decoder stage step 
@torch.inference_mode()
def _decoder_stage_step(
    model,
    role: FlexibleHybridRole,
    dec_stage,
    dec_stage_tp,
    cur_input_ids: torch.Tensor,
    enc_out: torch.Tensor,
    enc_mask_bool: torch.Tensor,
    hidden_step: Optional[torch.Tensor],
    past: Optional[object],
    pos_bias_in: Optional[torch.Tensor],
):
    # Early return if no stages available
    if dec_stage is None and dec_stage_tp is None:
        return hidden_step, past, pos_bias_in

    if role.tp > 1 and role.pp > 1 and dec_stage_tp is not None:
        try:
            p0 = next(dec_stage_tp.parameters())
            stage_device = p0.device
            stage_dtype = p0.dtype
        except StopIteration:
            stage_device = cur_input_ids.device
            stage_dtype = torch.float32

        q_len = int(cur_input_ids.size(1))

        # Stage 0 may need to compute position bias once (or reuse pos_bias_in if it exists)
        pos_bias_local = pos_bias_in
        if role.pp_idx == 0 and pos_bias_local is None:
            try:
                pos_bias_local = dec_stage_tp._compute_self_bias(
                    q_len=q_len,
                    dtype=stage_dtype,
                    device=stage_device,
                )
            except Exception as e:
                if dist.get_rank() == role.global_rank:
                    print(
                        f"[LLMEdger] PP{role.pp_idx}/TP{role.tp_idx}: "
                        f"failed to compute position_bias on stage 0: {e}",
                        flush=True,
                    )
                pos_bias_local = None

        hidden_out = dec_stage_tp.forward_step(
            cur_input_ids=cur_input_ids.to(stage_device),
            encoder_hidden_states=enc_out.to(stage_device),
            enc_attn_mask=enc_mask_bool.to(stage_device),
            hidden_states_in=hidden_step.to(stage_device) if hidden_step is not None else None,
            position_bias_in=pos_bias_local,
        )

        # Gather on TP master to assemble full hidden dimension if we sharded d_model
        tp = _TPShim(role.tp_group, role.tp_idx, role.tp)
        d_model = getattr(model.config, "d_model", hidden_out.size(-1))
        D = int(hidden_out.size(-1))

        if role.tp_group is not None and (D * role.tp == d_model):
            if role.is_stage_master:
                hidden_full = tp.all_gather_cat_lastdim_on_master(
                    hidden_out, expect_full_dim=d_model
                )
                hidden_out = hidden_full
            else:
                _ = tp.all_gather_cat_lastdim_on_master(
                    hidden_out, expect_full_dim=d_model
                )
                hidden_out = None

        return hidden_out, None, pos_bias_local

    device = next(model.parameters()).device

    if role.is_stage_master:
        effective_pos_bias = pos_bias_in
        if role.tp == 1 and pos_bias_in is not None:
            # Check if previous stage had TP > 1
            prev_tp = role.stage_tp_list[role.pp_idx - 1] if role.pp_idx > 0 else 1
            if prev_tp > 1:
                # Invalidate the cached bias - let T5 recompute it for full self-attention
                effective_pos_bias = None
        

        try:
            hidden, past_out, pos_bias_out = dec_stage(
                hidden_states=hidden_step.to(device),
                encoder_hidden_states=enc_out.to(device),
                attention_mask=None,
                encoder_attention_mask=enc_mask_bool.to(device),
                past_key_values=past,
                use_cache=True,
                position_bias=effective_pos_bias,  
            )
        except RuntimeError as e:

            msg = str(e)
            if "doesn't match the broadcast shape" in msg or "output with shape" in msg:
                hidden, past_out, pos_bias_out = dec_stage(
                    hidden_states=hidden_step.to(device),
                    encoder_hidden_states=enc_out.to(device),
                    attention_mask=None,
                    encoder_attention_mask=enc_mask_bool.to(device),
                    past_key_values=past,
                    use_cache=True,
                    position_bias=None,
                )
            else:
                raise
    else:
        hidden, past_out, pos_bias_out = None, past, pos_bias_in

    if role.tp > 1 and role.tp_group is not None:
        # Broadcast hidden state
        if role.is_stage_master:
            shp = torch.tensor(list(hidden.shape), dtype=torch.int64, device=device)
        else:
            shp = torch.empty(3, dtype=torch.int64, device=device)
        dist.broadcast(shp, src=role.stage_master_rank(), group=role.tp_group)
        B, Tm, Dm = map(int, shp.tolist())
        if not role.is_stage_master:
            hidden = torch.empty(B, Tm, Dm, dtype=enc_out.dtype, device=device)
        dist.broadcast(hidden, src=role.stage_master_rank(), group=role.tp_group)

        #Broadcast position bias (optional)
        flag = (
            torch.tensor(
                [1 if pos_bias_out is not None else 0],
                dtype=torch.int64,
                device=device,
            )
            if role.is_stage_master
            else torch.empty(1, dtype=torch.int64, device=device)
        )
        dist.broadcast(flag, src=role.stage_master_rank(), group=role.tp_group)
        if int(flag.item()) == 1:
            if role.is_stage_master:
                pbshp = torch.tensor(list(pos_bias_out.shape), dtype=torch.int64, device=device)
            else:
                pbshp = torch.empty(4, dtype=torch.int64, device=device)
            dist.broadcast(pbshp, src=role.stage_master_rank(), group=role.tp_group)
            H, A, T1, T2 = map(int, pbshp.tolist())
            if not role.is_stage_master:
                pos_bias_out = torch.empty(H, A, T1, T2, dtype=hidden.dtype, device=device)
            dist.broadcast(pos_bias_out, src=role.stage_master_rank(), group=role.tp_group)
        else:
            pos_bias_out = None

    return hidden, past_out, pos_bias_out

# Encoder Prefill (Flexible)
@torch.inference_mode()
def run_flexible_prefill_infer(
    model: AutoModelForSeq2SeqLM,
    tok: AutoTokenizer,
    role: FlexibleHybridRole,
    input_text: str,
    send_tag_base: int = 1100,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, float]]:
    if role.phase != "enc":
        return None, None, {}

    rank = dist.get_rank()
    device = next(model.parameters()).device
    
    pp_transfer_time = 0.0
    compute_time = 0.0
    
    reset_global_tp_timers()

    # Tokenize on rank 0
    if rank == 0 and role.pp_idx == 0:
        enc_inputs = tok(input_text, return_tensors="pt")
        if enc_inputs.get("attention_mask") is None:
            pad_id = getattr(model.config, "pad_token_id", tok.pad_token_id)
            enc_inputs["attention_mask"] = (enc_inputs["input_ids"] != pad_id).long()
        input_ids = enc_inputs["input_ids"]
        attn_bool = enc_inputs["attention_mask"].bool()
    else:
        input_ids = torch.empty(0, dtype=torch.long)
        attn_bool = torch.empty(0, dtype=torch.bool)

    # Stage-0 TP share
    if role.pp_idx == 0 and role.tp > 1 and role.tp_group is not None:
        shp = (torch.tensor([input_ids.size(0), input_ids.size(1)], dtype=torch.int64)
               if input_ids.numel() > 0 else torch.tensor([0, 0], dtype=torch.int64))
        dist.broadcast(shp, src=role.stage_master_rank(), group=role.tp_group)
        B0, S0 = map(int, shp.tolist())
        if rank != role.stage_master_rank():
            input_ids = torch.empty(B0, S0, dtype=torch.long)
            attn_bool = torch.empty(B0, S0, dtype=torch.bool)
        if B0 > 0:
            dist.broadcast(input_ids, src=role.stage_master_rank(), group=role.tp_group)
            dist.broadcast(attn_bool, src=role.stage_master_rank(), group=role.tp_group)

    # Broadcast to all encoder ranks (from rank 0 who tokenized)
    if role.phase_group is not None:
        if rank == 0:
            mshape = torch.tensor([attn_bool.size(0), attn_bool.size(1)], dtype=torch.int64)
        else:
            mshape = torch.empty(2, dtype=torch.int64)
        dist.broadcast(mshape, src=0, group=role.phase_group)
        MB, MS = map(int, mshape.tolist())
        if rank != 0:
            attn_bool = torch.empty(MB, MS, dtype=torch.bool)
        dist.broadcast(attn_bool, src=0, group=role.phase_group)

    # Receive from previous stage
    hidden_in, pos_bias_in = None, None
    if role.prev_stage_master_rank() is not None and role.is_stage_master:
        hidden_in, pos_bias_in = pp_recv_from_prev_stage(
            role, tag_base=send_tag_base, dtype=next(model.parameters()).dtype, device=device
        )

    # Share within TP group
    if role.pp_idx > 0 and role.tp > 1 and role.tp_group is not None:
        if role.is_stage_master:
            shp = torch.tensor(list(hidden_in.shape), dtype=torch.int64, device=device)
        else:
            shp = torch.empty(3, dtype=torch.int64, device=device)
        dist.broadcast(shp, src=role.stage_master_rank(), group=role.tp_group)
        Bp, Sp, Dp = map(int, shp.tolist())
        if not role.is_stage_master:
            hidden_in = torch.empty(Bp, Sp, Dp, dtype=next(model.parameters()).dtype, device=device)
        dist.broadcast(hidden_in, src=role.stage_master_rank(), group=role.tp_group)
        
        # pos_bias
        f = (torch.tensor([1 if pos_bias_in is not None else 0], dtype=torch.int64, device=device)
             if role.is_stage_master else torch.empty(1, dtype=torch.int64, device=device))
        dist.broadcast(f, src=role.stage_master_rank(), group=role.tp_group)
        if int(f.item()) == 1:
            if role.is_stage_master:
                pbshp = torch.tensor(list(pos_bias_in.shape), dtype=torch.int64, device=device)
            else:
                pbshp = torch.empty(4, dtype=torch.int64, device=device)
            dist.broadcast(pbshp, src=role.stage_master_rank(), group=role.tp_group)
            H, A, T1, T2 = map(int, pbshp.tolist())
            if not role.is_stage_master:
                pos_bias_in = torch.empty(H, A, T1, T2, dtype=hidden_in.dtype, device=device)
            dist.broadcast(pos_bias_in, src=role.stage_master_rank(), group=role.tp_group)
        else:
            pos_bias_in = None

    t_compute_start = time.perf_counter()
    hidden_out, pos_bias_out = _encoder_stage_forward(
        model,
        role,
        input_ids if role.pp_idx == 0 else None,
        attn_bool,
        hidden_in,
        pos_bias_in,
    )
    compute_time += time.perf_counter() - t_compute_start

    # Send to next stage
    if role.next_stage_master_rank() is not None and role.is_stage_master:
        t_transfer_start = time.perf_counter()
        pp_send_to_next_stage(hidden_out, role, tag_base=send_tag_base, with_pos_bias=pos_bias_out)
        pp_transfer_time += time.perf_counter() - t_transfer_start

    is_last = (role.pp_idx == role.pp - 1)
    
    tp_timers = get_global_tp_timers()
    
    metrics = {
        "pp_transfer_s": pp_transfer_time,
        "compute_s": compute_time,
        "tp_all_reduce_s": tp_timers["all_reduce_s"],
        "tp_all_gather_s": tp_timers["all_gather_s"],
        "tp_comm_total_s": tp_timers["total_tp_comm_s"],
    }
    
    if role.is_stage_master and is_last:
        return hidden_out, attn_bool, metrics
    return None, None, metrics

# Decoder Generation
@torch.inference_mode()
def run_flexible_decode_infer(
    model: AutoModelForSeq2SeqLM,
    tok: AutoTokenizer,
    role: FlexibleHybridRole,
    enc_out: torch.Tensor,
    enc_mask_bool: torch.Tensor,
    *,
    max_new_tokens: int,
    fixed_output_length: bool,
    dec_master_rank: int,
    send_tag_base: int = 2100,
) -> Tuple[str, dict]:
    is_decoder = (role.phase == "dec")
    device = next(model.parameters()).device
    
    pp_transfer_time = 0.0
    compute_time = 0.0
    
    reset_global_tp_timers()

    # Fast path: pp==1 & tp>1
    if is_decoder and role.pp == 1 and role.tp > 1 and role.tp_group is not None:
        # Use cached wrapper (with KV cache reset)
        dec_tp = get_or_build_decoder_wrapper(model, role.tp_group, role.tp_idx, role.tp)

        start_id = getattr(model.config, "decoder_start_token_id", None) or tok.pad_token_id
        eos_id = tok.eos_token_id if tok.eos_token_id is not None else start_id

        B = enc_out.size(0)
        cur_ids = torch.full((B, 1), start_id, dtype=torch.long, device=device)

        # Warm step
        _ = dec_tp.forward_step(
            cur_input_ids=cur_ids,
            encoder_hidden_states=enc_out,
            enc_attn_mask=enc_mask_bool,
        )

        lm_head = getattr(model, "lm_head", None) or (
            model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        )
        if lm_head is None:
            raise RuntimeError("Could not find lm_head")

        master_global = role.stage_master_rank()
        gen_tokens: Optional[List[torch.Tensor]] = [] if role.is_stage_master else None

        for step in range(max_new_tokens):
            t_compute_start = time.perf_counter()
            last_h = dec_tp.forward_step(
                cur_input_ids=cur_ids,
                encoder_hidden_states=enc_out,
                enc_attn_mask=enc_mask_bool,
            )
            compute_time += time.perf_counter() - t_compute_start

            if role.is_stage_master:
                logits = lm_head(last_h)
                next_id = torch.argmax(logits[:, -1, :], dim=-1)
            else:
                next_id = torch.empty(B, dtype=torch.long, device=device)

            dist.broadcast(next_id, src=master_global, group=role.phase_group)
            cur_ids = torch.cat([cur_ids, next_id.view(B, 1)], dim=1)

            stop_now = False
            if role.is_stage_master and gen_tokens is not None:
                gen_tokens.append(next_id.view(B, 1))
                if not fixed_output_length and eos_id is not None:
                    stop_now = bool((next_id == eos_id).any())
                if (step + 1) >= max_new_tokens:
                    stop_now = True

            flag = (
                torch.tensor([1 if stop_now else 0], dtype=torch.int64, device=device)
                if role.is_stage_master else torch.empty(1, dtype=torch.int64, device=device)
            )
            dist.broadcast(flag, src=master_global, group=role.phase_group)
            if int(flag.item()) == 1:
                break


        if role.is_stage_master and gen_tokens is not None:
            ids = torch.cat(gen_tokens, dim=1)
            shape = torch.tensor([ids.size(0), ids.size(1)], dtype=torch.int64, device=device)
            dist.broadcast(shape, src=dec_master_rank)
            dist.broadcast(ids, src=dec_master_rank)
            text = tok.batch_decode(ids.cpu(), skip_special_tokens=True)[0]
            tp_timers = get_global_tp_timers()
            metrics = {
                "new_tokens": ids.size(1),
                "pp_transfer_s": pp_transfer_time,
                "compute_s": compute_time,
                "tp_all_reduce_s": tp_timers["all_reduce_s"],
                "tp_all_gather_s": tp_timers["all_gather_s"],
                "tp_comm_total_s": tp_timers["total_tp_comm_s"],
            }
            return text, metrics
        else:
            shape = torch.empty(2, dtype=torch.int64, device=device)
            dist.broadcast(shape, src=dec_master_rank)
            Bb, Tt = map(int, shape.tolist())
            ids = torch.empty(Bb, Tt, dtype=torch.long, device=device)
            dist.broadcast(ids, src=dec_master_rank)
            text = tok.batch_decode(ids.cpu(), skip_special_tokens=True)[0] if dist.get_rank() == 0 else ""
            tp_timers = get_global_tp_timers()
            metrics = {
                "new_tokens": Tt,
                "pp_transfer_s": pp_transfer_time,
                "compute_s": compute_time,
                "tp_all_reduce_s": tp_timers["all_reduce_s"],
                "tp_all_gather_s": tp_timers["all_gather_s"],
                "tp_comm_total_s": tp_timers["total_tp_comm_s"],
            }
            return text, metrics

    # PP path
    if is_decoder:
        num_d = len(model.decoder.block)
        s, e = partition_layers(num_d, role.pp, role.pp_idx)
        is_first = (role.pp_idx == 0)
        is_last = (role.pp_idx == role.pp - 1)

        dec_stage = T5DecoderStage(model.decoder, s, e, is_last_stage=is_last) if s < e else None
        
        dec_stage_tp = None
        if role.tp > 1 and role.pp > 1 and s < e:
            # Use cached stage wrapper (with KV cache reset)
            dec_stage_tp = get_or_build_decoder_stage_tp_wrapper(
                model, s, e, is_first, is_last, role.tp_group, role.tp_idx, role.tp
            )
        
        lm_head = model.lm_head if (is_last and role.is_stage_master) else None
        dec_embed = model.decoder.embed_tokens if is_first else None

        B = enc_out.size(0)
        start_id = getattr(model.config, "decoder_start_token_id", None) or tok.pad_token_id
        eos_id = tok.eos_token_id
        next_token = torch.full((B, 1), start_id, dtype=torch.long, device=device)
        
        cur_ids = next_token.clone()

        if role.tp > 1 and role.pp_idx == 0 and role.tp_group is not None:
            dist.broadcast(next_token, src=role.stage_master_rank(), group=role.tp_group)
            dist.broadcast(cur_ids, src=role.stage_master_rank(), group=role.tp_group)

        gen_tokens: Optional[List[torch.Tensor]] = [] if (is_last and role.is_stage_master) else None
        past = None
        pos_bias = None

        def _prev_master() -> Optional[int]:
            return role.prev_stage_master_rank()

        def _next_master() -> Optional[int]:
            return role.next_stage_master_rank()

        for t in range(max_new_tokens):
            # Stage input
            if role.pp_idx == 0:
                if dec_embed is None:
                    raise RuntimeError("decoder.embed_tokens must be on stage 0")
                hidden_step = dec_embed(next_token)
                pos_bias = None
            else:
                hidden_step = None
                prev_m = _prev_master()
                if role.is_stage_master:
                    shp = torch.empty(3, dtype=torch.int64, device=device)
                    dist.recv(shp, src=prev_m, tag=send_tag_base + 2 * t)
                    Bm, Tm, Dm = map(int, shp.tolist())
                    hidden_step = torch.empty(Bm, Tm, Dm, dtype=enc_out.dtype, device=device)
                    dist.recv(hidden_step, src=prev_m, tag=send_tag_base + 2 * t + 1)
                    # Receive position_bias flag and data if present
                    flag = torch.empty(1, dtype=torch.int64, device=device)
                    dist.recv(flag, src=prev_m, tag=send_tag_base + 2 * t + 2)
                    if int(flag.item()) == 1:
                        pbshp = torch.empty(4, dtype=torch.int64, device=device)
                        dist.recv(pbshp, src=prev_m, tag=send_tag_base + 2 * t + 3)
                        H, A, T1, T2 = map(int, pbshp.tolist())
                        pos_bias = torch.empty(H, A, T1, T2, dtype=enc_out.dtype, device=device)
                        dist.recv(pos_bias, src=prev_m, tag=send_tag_base + 2 * t + 4)
                    else:
                        pos_bias = None
                else:
                    hidden_step, pos_bias = None, None

                # Intra-stage TP share (both hidden_step and pos_bias)
                if role.tp > 1 and role.tp_group is not None:
                    if role.is_stage_master:
                        shp = torch.tensor(list(hidden_step.shape), dtype=torch.int64, device=device)
                    else:
                        shp = torch.empty(3, dtype=torch.int64, device=device)
                    dist.broadcast(shp, src=role.stage_master_rank(), group=role.tp_group)
                    Bm, Tm, Dm = map(int, shp.tolist())
                    if not role.is_stage_master:
                        hidden_step = torch.empty(Bm, Tm, Dm, dtype=enc_out.dtype, device=device)
                    dist.broadcast(hidden_step, src=role.stage_master_rank(), group=role.tp_group)
                    # Broadcast position_bias within stage
                    f = (torch.tensor([1 if pos_bias is not None else 0], dtype=torch.int64, device=device)
                         if role.is_stage_master else torch.empty(1, dtype=torch.int64, device=device))
                    dist.broadcast(f, src=role.stage_master_rank(), group=role.tp_group)
                    if int(f.item()) == 1:
                        if role.is_stage_master:
                            pbshp = torch.tensor(list(pos_bias.shape), dtype=torch.int64, device=device)
                        else:
                            pbshp = torch.empty(4, dtype=torch.int64, device=device)
                        dist.broadcast(pbshp, src=role.stage_master_rank(), group=role.tp_group)
                        H, A, T1, T2 = map(int, pbshp.tolist())
                        if not role.is_stage_master:
                            pos_bias = torch.empty(H, A, T1, T2, dtype=enc_out.dtype, device=device)
                        dist.broadcast(pos_bias, src=role.stage_master_rank(), group=role.tp_group)
                    else:
                        pos_bias = None

            # Local decoder slice
            t_compute_start = time.perf_counter()
            hidden_out, past, pos_bias = _decoder_stage_step(
                model=model,
                role=role,
                dec_stage=dec_stage,
                dec_stage_tp=dec_stage_tp,
                cur_input_ids=cur_ids,
                enc_out=enc_out,
                enc_mask_bool=enc_mask_bool,
                hidden_step=hidden_step,
                past=past,
                pos_bias_in=pos_bias,
            )
            compute_time += time.perf_counter() - t_compute_start

            # Pass to next or choose token
            nxt = _next_master()
            if nxt is not None and role.is_stage_master:
                t_transfer_start = time.perf_counter()
                # Send position_bias to next stage (same as working version)
                pp_send_to_next_stage(hidden_out, role, tag_base=send_tag_base + 2 * t, with_pos_bias=pos_bias)
                pp_transfer_time += time.perf_counter() - t_transfer_start

            stop_now = False
            if nxt is None:
                if role.is_stage_master:
                    if lm_head is None:
                        raise RuntimeError("Last decoder stage master must own lm_head")
                    if hidden_out is None:
                        raise RuntimeError("Last decoder stage master must have valid hidden_out")
                    last_h = hidden_out[:, -1, :]
                    next_token = torch.argmax(lm_head(last_h), dim=-1, keepdim=True)
                    if gen_tokens is not None:
                        gen_tokens.append(next_token)
                    if not fixed_output_length and eos_id is not None:
                        stop_now = bool((next_token == eos_id).any())
                    if (t + 1) >= max_new_tokens:
                        stop_now = True

            # Per-step broadcast
            # Last master is the first rank of the last PP stage (pp-1)
            last_master = role.phase_base + sum(role.stage_tp_list[:role.pp - 1])
            if is_decoder:
                if not (role.is_stage_master and nxt is None):
                    next_token = torch.empty(B, 1, dtype=torch.long, device=device)
                dist.broadcast(next_token, src=last_master, group=role.phase_group)
                flag_tensor = (
                    torch.tensor([1 if stop_now else 0], dtype=torch.int64, device=device)
                    if (role.is_stage_master and nxt is None)
                    else torch.empty(1, dtype=torch.int64, device=device)
                )
                dist.broadcast(flag_tensor, src=last_master, group=role.phase_group)
                
                cur_ids = torch.cat([cur_ids, next_token], dim=1)
                
                if int(flag_tensor.item()) == 1:
                    break


        # Final broadcast
        if gen_tokens is not None:
            ids = torch.cat(gen_tokens, dim=1)
            shape = torch.tensor([ids.size(0), ids.size(1)], dtype=torch.int64, device=device)
            dist.broadcast(shape, src=dec_master_rank)
            dist.broadcast(ids, src=dec_master_rank)
            text = tok.batch_decode(ids.cpu(), skip_special_tokens=True)[0]
            tp_timers = get_global_tp_timers()
            metrics = {
                "new_tokens": ids.size(1),
                "pp_transfer_s": pp_transfer_time,
                "compute_s": compute_time,
                "tp_all_reduce_s": tp_timers["all_reduce_s"],
                "tp_all_gather_s": tp_timers["all_gather_s"],
                "tp_comm_total_s": tp_timers["total_tp_comm_s"],
            }
            return text, metrics
        else:
            shape = torch.empty(2, dtype=torch.int64, device=device)
            dist.broadcast(shape, src=dec_master_rank)
            Bb, Tt = map(int, shape.tolist())
            ids = torch.empty(Bb, Tt, dtype=torch.long, device=device)
            dist.broadcast(ids, src=dec_master_rank)
            text = tok.batch_decode(ids.cpu(), skip_special_tokens=True)[0] if dist.get_rank() == 0 else ""
            tp_timers = get_global_tp_timers()
            metrics = {
                "new_tokens": Tt,
                "pp_transfer_s": pp_transfer_time,
                "compute_s": compute_time,
                "tp_all_reduce_s": tp_timers["all_reduce_s"],
                "tp_all_gather_s": tp_timers["all_gather_s"],
                "tp_comm_total_s": tp_timers["total_tp_comm_s"],
            }
            return text, metrics

    # Non-decoder ranks
    shape = torch.empty(2, dtype=torch.int64, device=device)
    dist.broadcast(shape, src=dec_master_rank)
    Bb, Tt = map(int, shape.tolist())
    ids = torch.empty(Bb, Tt, dtype=torch.long, device=device)
    dist.broadcast(ids, src=dec_master_rank)
    text = tok.batch_decode(ids.cpu(), skip_special_tokens=True)[0] if dist.get_rank() == 0 else ""
    tp_timers = get_global_tp_timers()
    metrics = {
        "new_tokens": Tt,
        "pp_transfer_s": pp_transfer_time,
        "compute_s": compute_time,
        "tp_all_reduce_s": tp_timers["all_reduce_s"],
        "tp_all_gather_s": tp_timers["all_gather_s"],
        "tp_comm_total_s": tp_timers["total_tp_comm_s"],
    }
    return text, metrics



# runner function
@torch.inference_mode()
def run_flexible_hybrid_inference(
    model_path: str,
    input_text: str,
    enc_schedule, 
    dec_schedule,  
    *,
    max_new_tokens: int = 32,
    fixed_output_length: bool = False,
) -> Tuple[str, Dict[str, float]]:
    _ensure_dist("gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    
    topo = FlexibleTopo(enc_schedule, dec_schedule)
    
    # CPU threads
    def _int_env(k, default):
        try: return int(os.environ.get(k, default))
        except Exception: return default
    cpu_count = os.cpu_count() or 1
    threads = _int_env("CPU_THREADS", max(1, min(cpu_count, 7)))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["NUMEXPR_NUM_THREADS"] = str(threads)
    os.environ.setdefault("OMP_PROC_BIND", "close")
    os.environ.setdefault("OMP_PLACES", "cores")
    os.environ.setdefault("KMP_AFFINITY", "granularity=fine,compact,1,0")
    torch.set_num_threads(threads)

    # Build role first (needed for configuration tracking)
    role = build_flexible_hybrid_role(rank, world_size, topo)
    
    # Load tokenizer (not cached, lightweight)
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    
    # Load model with caching and low_cpu_mem_usage
    device = torch.device("cpu")

    # Load model with singleton pattern (full model without selective loading)
    global _MODEL_SINGLETON
    
    if _MODEL_SINGLETON is None:
        _MODEL_SINGLETON = AutoModelForSeq2SeqLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,  # CRITICAL: Streaming load to avoid memory spikes
            local_files_only=True
        ).to(device).eval()
    
    model = _MODEL_SINGLETON
    
    if getattr(model.config, "pad_token_id", None) is None and tok.pad_token_id is not None:
        model.config.pad_token_id = tok.pad_token_id
    if getattr(model.config, "decoder_start_token_id", None) is None:
        model.config.decoder_start_token_id = model.config.pad_token_id

    t_enc0 = time.perf_counter()
    enc_out, enc_mask_bool, enc_metrics = run_flexible_prefill_infer(model, tok, role, input_text)

    # Handoff: last encoder stage master → first decoder stage master
    enc_master = sum(topo.enc_tp_list[:-1]) if topo.enc_pp > 0 else 0
    dec_first_master = topo.enc_world
    
    if topo.enc_pp > 0:
        if rank == enc_master and enc_out is not None:
            shp = torch.tensor(list(enc_out.shape), dtype=torch.int64, device=device)
            dist.send(shp, dst=dec_first_master)
            dist.send(enc_out, dst=dec_first_master)
            dist.send(enc_mask_bool, dst=dec_first_master)
        elif rank == dec_first_master:
            shp = torch.empty(3, dtype=torch.int64, device=device)
            dist.recv(shp, src=enc_master)
            B, S, D = map(int, shp.tolist())
            enc_recv = torch.empty(B, S, D, dtype=next(model.parameters()).dtype, device=device)
            mask_recv = torch.empty(B, S, dtype=torch.bool, device=device)
            dist.recv(enc_recv, src=enc_master)
            dist.recv(mask_recv, src=enc_master)
            enc_out = enc_recv
            enc_mask_bool = mask_recv
    
    # Broadcast to all decoder ranks
    if role.phase == "dec" and role.phase_group is not None:
        if rank == dec_first_master:
            shp = torch.tensor(list(enc_out.shape), dtype=torch.int64, device=device)
        else:
            shp = torch.empty(3, dtype=torch.int64, device=device)
        dist.broadcast(shp, src=dec_first_master, group=role.phase_group)
        
        B, S, D = map(int, shp.tolist())
        if rank != dec_first_master:
            enc_out = torch.empty(B, S, D, dtype=next(model.parameters()).dtype, device=device)
            enc_mask_bool = torch.empty(B, S, dtype=torch.bool, device=device)
        
        dist.broadcast(enc_out, src=dec_first_master, group=role.phase_group)
        dist.broadcast(enc_mask_bool, src=dec_first_master, group=role.phase_group)
    
    if dist.is_initialized():
        dist.barrier()
    t_enc1 = time.perf_counter()
    # if rank == 0:
    #     print("[LLMEdger] Finish encoding; Start decoding", flush=True)

    # Decode
    dec_master_rank = topo.enc_world + sum(topo.dec_tp_list[:-1]) if topo.dec_pp > 0 else topo.enc_world
    t_dec0 = time.perf_counter()
    text, dec_metrics = run_flexible_decode_infer(
        model, tok, role, enc_out, enc_mask_bool,
        max_new_tokens=max_new_tokens,
        fixed_output_length=fixed_output_length,
        dec_master_rank=dec_master_rank,
    )
    if dist.is_initialized():
        dist.barrier()
    t_dec1 = time.perf_counter()
    
    # Aggregate timing (same strategy as original)
    local_tp_metrics = torch.tensor([
        enc_metrics.get("tp_all_reduce_s", 0.0),
        enc_metrics.get("tp_comm_total_s", 0.0),
        enc_metrics.get("compute_s", 0.0),
        dec_metrics.get("tp_all_reduce_s", 0.0),
        dec_metrics.get("tp_comm_total_s", 0.0),
        dec_metrics.get("compute_s", 0.0),
    ], dtype=torch.float64, device=device)
    
    if role.tp > 1 and role.tp_group is not None:
        dist.all_reduce(local_tp_metrics, op=dist.ReduceOp.MAX, group=role.tp_group)
    
    if not role.is_stage_master:
        local_tp_metrics.zero_()
    
    dist.all_reduce(local_tp_metrics, op=dist.ReduceOp.SUM)
    
    local_pp_metrics = torch.tensor([
        enc_metrics.get("pp_transfer_s", 0.0),
        dec_metrics.get("pp_transfer_s", 0.0),
    ], dtype=torch.float64, device=device)
    
    dist.all_reduce(local_pp_metrics, op=dist.ReduceOp.SUM)
    
    enc_tp_comm_total = float(local_tp_metrics[1].item())
    enc_compute_total = float(local_tp_metrics[2].item())
    dec_tp_comm_total = float(local_tp_metrics[4].item())
    dec_compute_total = float(local_tp_metrics[5].item())
    enc_pp_transfer_total = float(local_pp_metrics[0].item())
    dec_pp_transfer_total = float(local_pp_metrics[1].item())
    
    enc_pure_compute = enc_compute_total - enc_tp_comm_total
    dec_pure_compute = dec_compute_total - dec_tp_comm_total

    if rank == 0:

        timings = {
            "prefill_s": t_enc1 - t_enc0,
            "prefill_compute_s": enc_pure_compute,
            "prefill_tp_comm_s": enc_tp_comm_total,
            "prefill_pp_transfer_s": enc_pp_transfer_total,
            "decode_s":  t_dec1 - t_dec0,
            "decode_compute_s": dec_pure_compute,
            "decode_tp_comm_s": dec_tp_comm_total,
            "decode_pp_transfer_s": dec_pp_transfer_total,
            "total_s":   (t_enc1 - t_enc0) + (t_dec1 - t_dec0),
            "new_tokens": dec_metrics.get("new_tokens", 0),
        }

        print("\n=== TIMINGS (seconds) ===")
        for k, v in timings.items():
            if isinstance(v, float):
                print(f"{k}: {v:.6f}")
            else:
                print(f"{k}: {v}")
        print(f"[Output]: {text} | [Inference Time]: {timings['total_s']:.4f}s")

    timings = {
        "prefill_s": t_enc1 - t_enc0,
        "prefill_compute_s": enc_pure_compute,
        "prefill_tp_comm_s": enc_tp_comm_total,
        "prefill_pp_transfer_s": enc_pp_transfer_total,
        "decode_s":  t_dec1 - t_dec0,
        "decode_compute_s": dec_pure_compute,
        "decode_tp_comm_s": dec_tp_comm_total,
        "decode_pp_transfer_s": dec_pp_transfer_total,
        "total_s":   (t_enc1 - t_enc0) + (t_dec1 - t_dec0),
        "new_tokens": dec_metrics.get("new_tokens", 0),
    }
    
    # clean 
    try:
        # Delete intermediate variables
        encoder_output = None
        past_key_values = None
        generated_ids = None
        attention_mask = None
        
        del encoder_output, past_key_values, generated_ids, attention_mask
    except:
        pass  # Variables might not exist in all code paths
    
    gc.collect()
    
    return (text if rank == 0 else ""), timings