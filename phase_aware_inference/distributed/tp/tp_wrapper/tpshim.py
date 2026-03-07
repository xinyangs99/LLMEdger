import torch
import torch.nn as nn
import torch.distributed as dist
from typing import Optional, Tuple, List, Dict, Any

# --- TP shim for wrappers -----------------------------------------------------
class _TPShim:
    def __init__(self, group: Optional[dist.ProcessGroup], rank: int, world_size: int):
        self.group = group
        self.rank = rank
        self.world_size = world_size

    def all_gather_cat_lastdim_on_master(self, local: torch.Tensor, expect_full_dim: Optional[int] = None) -> Optional[torch.Tensor]:
        if self.group is None or self.world_size <= 1:
            return local
        parts = [torch.empty_like(local) for _ in range(self.world_size)]
        dist.all_gather(parts, local.contiguous(), group=self.group)
        full = torch.cat(parts, dim=-1)
        if expect_full_dim is not None and full.size(-1) != expect_full_dim:
            print(
                "tp_full_dim_mismatch",
                f"[hybrid][tp] gathered feature dim={full.size(-1)} != expected={expect_full_dim} (ok if wrapper already returned full)",
            )
        return full

    def all_gather_cat_vocab_on_master(self, local_logits: torch.Tensor) -> Optional[torch.Tensor]:
        if self.group is None or self.world_size <= 1:
            return local_logits
        parts = [torch.empty_like(local_logits) for _ in range(self.world_size)]
        dist.all_gather(parts, local_logits.contiguous(), group=self.group)
        full = torch.cat(parts, dim=-1)
        return full