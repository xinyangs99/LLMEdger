from typing import Optional, Tuple, List, Dict, Any
import torch
import torch.distributed as dist
from dataclasses import dataclass

# Topology 
@dataclass
class HybridRole:
    phase: str                 
    pp_idx: int
    tp_idx: int
    tp_group: Optional[dist.ProcessGroup]
    is_stage_master: bool
    phase_base: int
    pp: int
    tp: int
    world_size: int
    phase_group: dist.ProcessGroup   

    def stage_master_rank(self) -> int:
        return self.phase_base + self.pp_idx * self.tp 

    def next_stage_master_rank(self) -> int | None:
        return None if self.pp_idx >= self.pp - 1 else self.phase_base + (self.pp_idx + 1) * self.tp

    def prev_stage_master_rank(self) -> int | None:
        return None if self.pp_idx == 0 else self.phase_base + (self.pp_idx - 1) * self.tp

    def broadcast_stage_(self, tensor: torch.Tensor):
        if self.tp_group is None:
            return tensor
        dist.broadcast(tensor, src=self.stage_master_rank(), group=self.tp_group)
        return tensor

    def broadcast_phase_(self, tensor: torch.Tensor):
        dist.broadcast(tensor, src=self.stage_master_rank(), group=self.phase_group)
        return tensor


class Topo:
    def __init__(self, enc_pp: int, enc_tp: int, dec_pp: int, dec_tp: int):
        self.enc_pp, self.enc_tp = enc_pp, enc_tp
        self.dec_pp, self.dec_tp = dec_pp, dec_tp
        self.enc_world = enc_pp * enc_tp
        self.dec_world = dec_pp * dec_tp
        self.world_size = self.enc_world + self.dec_world

    def enc_world_ranks(self) -> List[int]:
        return list(range(self.enc_world))

    def dec_world_ranks(self) -> List[int]:
        return list(range(self.enc_world, self.enc_world + self.dec_world))

    def enc_tp_ranks(self, pp_i: int) -> List[int]:
        base = 0 + pp_i * self.enc_tp
        return [base + i for i in range(self.enc_tp)]

    def dec_tp_ranks(self, pp_i: int) -> List[int]:
        base = self.enc_world + pp_i * self.dec_tp
        return [base + i for i in range(self.dec_tp)]
