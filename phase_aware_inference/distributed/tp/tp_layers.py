# tp_layers.py
import time, torch, torch.distributed as dist
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from typing import Optional, List


#Global TP Timing Accumulator
global_tp_timers = {
    "all_reduce_s": 0.0,
    "all_gather_s": 0.0,
    "total_tp_comm_s": 0.0,
}

def reset_global_tp_timers():
    for k in global_tp_timers:
        global_tp_timers[k] = 0.0

def get_global_tp_timers() -> dict:
    return global_tp_timers.copy()

# ColumnParallelLinear 
class ColumnParallelLinear(nn.Module):
    def __init__(self, full_weight, full_bias, tp, gather_output: bool = True):
        super().__init__()
        self.tp = tp
        self.world_size = tp.world_size
        self.rank = tp.rank
        self.gather_output = gather_output

        out_features, in_features = full_weight.shape
        assert out_features % self.world_size == 0, \
            f"out_features={out_features} not divisible by TP={self.world_size}"

        shard = out_features // self.world_size
        start = self.rank * shard
        end = start + shard
        w = full_weight.detach()         
     
   
        parts = torch.chunk(w, self.world_size, dim=0)
        local_w = parts[self.rank].contiguous() 
        self.register_buffer("weight", local_w, persistent=False)

        if full_bias is not None:
            b_view = full_bias.narrow(0, start, end - start).detach()

            # ensure correct dtype
            if b_view.dtype is not torch.float32:
                b_view = b_view.to(torch.float32)

            # only make contiguous if necessary
            if not b_view.is_contiguous():
                b_view = b_view.contiguous()

            # register as non-persistent buffer (inference-safe, no autograd)
            self.register_buffer("bias", b_view, persistent=False)
        else:
            self.bias = None


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # local y shard: [*, out_shard]
        y_local = F.linear(x, self.weight, self.bias)
        if self.world_size == 1:
            return y_local

        # gather shards if a full vector is needed
        if self.gather_output:
            outs = [torch.empty_like(y_local) for _ in range(self.world_size)]
            
            # Timing for all_gather
            t_start = time.perf_counter()
            dist.all_gather(outs, y_local, group=self.tp.group)
            t_elapsed = time.perf_counter() - t_start
            global_tp_timers["all_gather_s"] += t_elapsed
            global_tp_timers["total_tp_comm_s"] += t_elapsed
            
            return torch.cat(outs, dim=-1) 
        else:
            return y_local  

# Row-parallel
class RowParallelLinear(nn.Module):
    def __init__(self, full_weight, full_bias, tp, input_is_sharded: bool = False):
        super().__init__()
        self.tp = tp
        self.world_size = tp.world_size
        self.rank = tp.rank
        self.input_is_sharded = input_is_sharded

        out_features, in_features = full_weight.shape
        assert in_features % self.world_size == 0, \
            f"in_features={in_features} not divisible by TP={self.world_size}"

        shard = in_features // self.world_size
        start = self.rank * shard
        end = start + shard

    
        w = full_weight.detach()
       

        parts = torch.chunk(w, self.world_size, dim=1)
        local_w = parts[self.rank].contiguous()
        self.register_buffer("weight", local_w, persistent=False)
  
    
        if full_bias is not None:
            b_full = full_bias.detach()
            if b_full.dtype is not torch.float32:
                b_full = b_full.to(torch.float32)
            if not b_full.is_contiguous():
                b_full = b_full.contiguous()
            self.register_buffer("bias", b_full, persistent=False)
        else:
            self.bias = None


        self.start, self.end = start, end

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.input_is_sharded:
            x = x[..., self.start:self.end]  
        y_partial = F.linear(x, self.weight, bias=None)  
 
        if self.world_size > 1:
            # Timing for all_reduce
            t_start = time.perf_counter()
            y64 = y_partial.to(torch.float64)
            dist.all_reduce(y64, op=dist.ReduceOp.SUM, group=self.tp.group)
            y_partial = y64.to(torch.float32)
            t_elapsed = time.perf_counter() - t_start
            global_tp_timers["all_reduce_s"] += t_elapsed
            global_tp_timers["total_tp_comm_s"] += t_elapsed

        if self.bias is not None:
            y_partial = y_partial + self.bias
        return y_partial