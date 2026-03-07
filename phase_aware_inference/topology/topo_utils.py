import torch
import torch.distributed as dist
from phase_aware_inference.topology.topo import Topo, HybridRole
from typing import Optional, Tuple, List, Dict, Any

def _build_phase_groups(topo: Topo):
    enc_world_group = dist.new_group(ranks=topo.enc_world_ranks()) if topo.enc_world > 0 else dist.group.WORLD
    dec_world_group = dist.new_group(ranks=topo.dec_world_ranks()) if topo.dec_world > 0 else dist.group.WORLD
    return enc_world_group, dec_world_group


def build_hybrid_role(enc_pp: int, enc_tp: int, dec_pp: int, dec_tp: int) -> HybridRole:
    topo = Topo(enc_pp, enc_tp, dec_pp, dec_tp)
    rank = dist.get_rank()
    enc_world_group, dec_world_group = _build_phase_groups(topo)

    # Create encoder TP groups
    enc_tp_groups = {}
    if enc_tp > 1:
        for pp_idx in range(enc_pp):
            tp_ranks = topo.enc_tp_ranks(pp_idx)
            group = dist.new_group(ranks=tp_ranks)
            enc_tp_groups[pp_idx] = group
    
    # Create decoder TP groups
    dec_tp_groups = {}
    if dec_tp > 1:
        for pp_idx in range(dec_pp):
            tp_ranks = topo.dec_tp_ranks(pp_idx)
            group = dist.new_group(ranks=tp_ranks)
            dec_tp_groups[pp_idx] = group


    if rank < topo.enc_world:
        phase = "enc"
        phase_base = 0
        local = rank - phase_base
        pp_idx = local // enc_tp
        tp_idx = local %  enc_tp
        tp_group = enc_tp_groups.get(pp_idx, None)
        return HybridRole(
            phase, pp_idx, tp_idx, tp_group, tp_idx == 0, phase_base,
            enc_pp, enc_tp, topo.world_size, phase_group=enc_world_group
        )
    else:
        phase = "dec"
        phase_base = topo.enc_world
        local = rank - phase_base
        pp_idx = local // dec_tp
        tp_idx = local %  dec_tp
        tp_group = dec_tp_groups.get(pp_idx, None)
        return HybridRole(
            phase, pp_idx, tp_idx, tp_group, tp_idx == 0, phase_base,
            dec_pp, dec_tp, topo.world_size, phase_group=dec_world_group
        )


def pp_send_to_next_stage(tensor: torch.Tensor, role: HybridRole, *, tag_base: int, with_pos_bias: Optional[torch.Tensor] = None):
    assert role.tp_idx == 0, "only stage master sends"
    dst = role.next_stage_master_rank()
    if dst is None:
        return
    shp = torch.tensor(list(tensor.shape), dtype=torch.int64, device=tensor.device)
    dist.send(shp, dst=dst, tag=tag_base)
    dist.send(tensor.contiguous(), dst=dst, tag=tag_base + 1)
    if with_pos_bias is None:
        dist.send(torch.tensor([0], dtype=torch.int64, device=tensor.device), dst=dst, tag=tag_base + 2)
    else:
        dist.send(torch.tensor([1], dtype=torch.int64, device=tensor.device), dst=dst, tag=tag_base + 2)
        pbshp = torch.tensor(list(with_pos_bias.shape), dtype=torch.int64, device=tensor.device)
        dist.send(pbshp, dst=dst, tag=tag_base + 3)
        dist.send(with_pos_bias.contiguous(), dst=dst, tag=tag_base + 4)

def pp_recv_from_prev_stage(role: HybridRole, *, tag_base: int, dtype: torch.dtype, device: torch.device) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    assert role.tp_idx == 0, "only stage master receives"
    src = role.prev_stage_master_rank()
    if src is None:
        return None, None
    shp = torch.empty(3, dtype=torch.int64, device=device)
    dist.recv(shp, src=src, tag=tag_base)
    Bp, Sp, Dp = map(int, shp.tolist())
    hidden = torch.empty(Bp, Sp, Dp, dtype=dtype, device=device)
    dist.recv(hidden, src=src, tag=tag_base + 1)
    flag = torch.empty(1, dtype=torch.int64, device=device)
    dist.recv(flag, src=src, tag=tag_base + 2)
    if int(flag.item()) == 1:
        pbshp = torch.empty(4, dtype=torch.int64, device=device)
        dist.recv(pbshp, src=src, tag=tag_base + 3)
        H, A, T1, T2 = map(int, pbshp.tolist())
        pos_bias = torch.empty(H, A, T1, T2, dtype=dtype, device=device)
        dist.recv(pos_bias, src=src, tag=tag_base + 4)
    else:
        pos_bias = None
    return hidden, pos_bias

# Encoder → Decoder handoff 
def handoff_enc_to_dec(enc_hidden: torch.Tensor, enc_mask: torch.Tensor, role: HybridRole, topo: Topo, *, tag: int = 9990):
    if role.phase == "enc" and role.tp_idx == 0 and role.pp_idx == role.pp - 1:
        dst = topo.enc_world
        shp = torch.tensor(list(enc_hidden.shape), dtype=torch.int64, device=enc_hidden.device)
        msk = torch.tensor(list(enc_mask.shape),   dtype=torch.int64, device=enc_mask.device)
        dist.send(shp, dst=dst, tag=tag)
        dist.send(enc_hidden.contiguous(), dst=dst, tag=tag + 1)
        dist.send(msk, dst=dst, tag=tag + 2)
        dist.send(enc_mask.contiguous(),   dst=dst, tag=tag + 3)

def recv_from_encoder(role: HybridRole, topo: Topo, *, dtype: torch.dtype, device: torch.device, tag: int = 9990) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    if role.phase != "dec" or role.pp_idx != 0 or role.tp_idx != 0:
        return None, None
    src = (topo.enc_pp - 1) * topo.enc_tp 
    shp = torch.empty(3, dtype=torch.int64, device=device)
    msk = torch.empty(2, dtype=torch.int64, device=device)
    dist.recv(shp, src=src, tag=tag)
    B, S, D = map(int, shp.tolist())
    enc_hidden = torch.empty(B, S, D, dtype=dtype, device=device)
    dist.recv(enc_hidden, src=src, tag=tag + 1)
    dist.recv(msk, src=src, tag=tag + 2)
    MB, MS = map(int, msk.tolist())
    enc_mask = torch.empty(MB, MS, dtype=torch.bool, device=device)
    dist.recv(enc_mask, src=src, tag=tag + 3)
    return enc_hidden, enc_mask

# Decoder next-token broadcast 
def dec_broadcast_next_token(next_token_id: torch.Tensor, role: HybridRole):
    dist.broadcast(next_token_id, src=role.stage_master_rank(), group=role.phase_group)
    return next_token_id
