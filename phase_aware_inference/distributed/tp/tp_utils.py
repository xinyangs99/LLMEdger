import os, torch.distributed as dist
from dataclasses import dataclass

@dataclass
class TPGroup:
    world_size: int
    rank: int
    group: dist.ProcessGroup

def init_dist(backend: str = "gloo") -> TPGroup:
    if dist.is_initialized():
        g = dist.group.WORLD
        return TPGroup(dist.get_world_size(g), dist.get_rank(g), g)
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
    master_port = os.environ.get("MASTER_PORT", "29500")
    os.environ.setdefault("MASTER_ADDR", master_addr)
    os.environ.setdefault("MASTER_PORT", master_port)
    dist.init_process_group(backend=backend,
                            init_method=f"tcp://{master_addr}:{master_port}",
                            rank=rank, world_size=world)
    g = dist.group.WORLD
    return TPGroup(world, rank, g)

def barrier(tp: TPGroup): dist.barrier(tp.group)
