from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, Dict
import os
import torch
import torch.distributed as dist
from datetime import timedelta
from phase_aware_inference.distributed.pp.pp_layers import (
    T5EncoderStage,
)

@dataclass
class PPEnv:
    rank: int
    world_size: int
    group: Optional[dist.ProcessGroup]

def ensure_dist_initialized(backend: str = "gloo", timeout_s: int = 6000) -> PPEnv:
    # ensure dist world is initialzed
    if not dist.is_available():
        return PPEnv(rank=0, world_size=1, group=None)

    if dist.is_initialized():
        return PPEnv(rank=dist.get_rank(), world_size=dist.get_world_size(), group=dist.group.WORLD)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size <= 1:
        return PPEnv(rank=0, world_size=1, group=None)

    master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
    master_port = os.environ.get("MASTER_PORT", "29500")

    dist.init_process_group(
        backend=backend,
        init_method=f"tcp://{master_addr}:{master_port}",
        world_size=world_size,
        rank=rank,
        timeout=timedelta(seconds=timeout_s),
    )
    return PPEnv(rank=dist.get_rank(), world_size=dist.get_world_size(), group=dist.group.WORLD)

def init_dist(backend: str = "gloo", timeout_s: int = 6000) -> PPEnv:
    return ensure_dist_initialized(backend=backend, timeout_s=timeout_s)


# PP group
@dataclass
class PPGroup:
    world_size: int
    rank: int
    num_stages: int

    @staticmethod
    def create(num_stages: int) -> "PPGroup":
        if not dist.is_available() or not dist.is_initialized():
            # single-process fallback
            assert 1 <= num_stages <= 1, "num_stages must be 1 when WORLD_SIZE==1"
            return PPGroup(world_size=1, rank=0, num_stages=1)

        ws = dist.get_world_size()
        rk = dist.get_rank()
        assert 1 <= num_stages <= ws, "num_stages must be in [1, WORLD_SIZE]"
        return PPGroup(world_size=ws, rank=rk, num_stages=num_stages)

    def is_first(self) -> bool: return self.rank == 0
    def is_last(self)  -> bool: return self.rank == self.num_stages - 1
    def prev_rank(self) -> Optional[int]: return None if self.is_first() else self.rank - 1
    def next_rank(self) -> Optional[int]: return None if self.is_last()  else self.rank + 1


_DTYPE_TO_CODE = {
    torch.float32: 0, torch.float16: 1, torch.bfloat16: 2, torch.float64: 3,
    torch.int64: 4, torch.int32: 5, torch.int16: 6, torch.int8: 7, torch.uint8: 8,
    torch.bool: 9,
}
_CODE_TO_DTYPE = {v: k for k, v in _DTYPE_TO_CODE.items()}

_MAX_DIMS = 8 

# utils
def send_tensor_auto(t: torch.Tensor, dst: int, tag: int, group=None):
    assert t.is_contiguous(), "send_tensor_auto: tensor must be contiguous()"
    t = t.to('cpu', non_blocking=False)
    shape = list(t.shape)
    ndim = len(shape)
    assert ndim <= _MAX_DIMS, f"Too many dims ({ndim}) for header (max {_MAX_DIMS})"

    header = torch.zeros(2 + _MAX_DIMS, dtype=torch.int64)
    header[0] = _DTYPE_TO_CODE[t.dtype]
    header[1] = ndim
    if ndim:
        header[2:2+ndim] = torch.tensor(shape, dtype=torch.int64)

    dist.send(header, dst=dst, tag=tag)
    dist.send(t,      dst=dst, tag=tag+1)

def recv_tensor_auto(src: int, tag: int, device=None, group=None) -> torch.Tensor:
    header = torch.empty(2 + _MAX_DIMS, dtype=torch.int64)
    dist.recv(header, src=src, tag=tag)
    code = int(header[0].item())
    ndim = int(header[1].item())
    shape = tuple(int(x) for x in header[2:2+ndim].tolist())
    dtype = _CODE_TO_DTYPE[code]

    out = torch.empty(shape, dtype=dtype, device='cpu')
    dist.recv(out, src=src, tag=tag+1)
    if device is not None:
        out = out.to(device, non_blocking=False)
    return out


def _pack_meta(t: torch.Tensor) -> torch.Tensor:
    shape = list(t.size())
    header = torch.tensor([_DTYPE_TO_CODE[t.dtype], len(shape), *shape],
                          dtype=torch.int64, device=t.device)
    return header

def _unpack_meta(hdr: torch.Tensor, device: torch.device) -> torch.Tensor:
    code, nd = int(hdr[0].item()), int(hdr[1].item())
    sizes = [int(x.item()) for x in hdr[2:2+nd]]
    dtype = _CODE_TO_DTYPE[code]   # <- not _DTYPE_TO_CODE
    return torch.empty(*sizes, dtype=dtype, device=device)


def isend_tensor_auto(t: torch.Tensor, dst: int, tag: int):
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("isend_tensor_auto requires torch.distributed initialized")
    hdr = _pack_meta(t)
    rh = dist.isend(hdr, dst=dst, tag=tag)
    rt = dist.isend(t.contiguous(), dst=dst, tag=tag+1)
    return rh, rt

def irecv_tensor_auto(src: int, tag: int, device: Optional[torch.device] = None):
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("irecv_tensor_auto requires torch.distributed initialized")
    if device is None:
        device = torch.device("cpu")
    hdr_buf = torch.empty(2 + _MAX_DIMS, dtype=torch.int64, device=device) 
    rh = dist.irecv(hdr_buf, src=src, tag=tag)
    def _finish():
        rh.wait()
        nd = int(hdr_buf[1].item())
        hdr = hdr_buf[:2+nd]
        t = _unpack_meta(hdr, device=device)
        rt = dist.irecv(t, src=src, tag=tag+1); rt.wait()
        return t
    return _finish


def bcast_from_last(t: torch.Tensor, pp: PPGroup) -> None:
    if not dist.is_available() or not dist.is_initialized() or pp.world_size == 1:
        return
    dist.broadcast(t, src=pp.num_stages - 1)

def barrier():
    if not dist.is_available() or not dist.is_initialized():
        return
    dist.barrier()


def _partition_layers(n_layers: int, n_stages: int) -> List[Tuple[int, int]]:
    base, extra = divmod(n_layers, n_stages)
    spans = []
    start = 0
    for i in range(n_stages):
        size = base + (1 if i < extra else 0)
        spans.append((start, start + size))
        start += size
    print(spans)
    return spans


@torch.inference_mode()
def pp_encoder_seq(enc_stack, input_ids, attn_bool, spans):
    x = None
    pos_bias = None
    for idx, (s, e) in enumerate(spans):
        stage = T5EncoderStage(
            enc_stack, s, e,
            is_first_stage=(idx == 0),
            is_last_stage=(idx == len(spans) - 1),
        )
        if idx == 0:
            x, pos_bias = stage(input_ids, None, attn_bool, position_bias_in=None)
        else:
            x, pos_bias = stage(None, x, attn_bool, position_bias_in=pos_bias)
    return x


@torch.inference_mode()
def pp_encode(model, input_ids: torch.Tensor, attention_mask_bool: torch.Tensor,
              pp_degree: int) -> torch.Tensor:
    enc_stack = model.encoder
    spans = _partition_layers(len(enc_stack.block), pp_degree)
    return pp_encoder_seq(enc_stack, input_ids, attention_mask_bool, spans)
