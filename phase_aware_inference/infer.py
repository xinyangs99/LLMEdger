import argparse
import os
import socket
import sys
from pathlib import Path
from typing import List, Tuple, Optional

from phase_aware_inference.model_inventory import ensure_model_available


def _find_free_port():
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class StageConfig:
    def __init__(self, start_layer: int, end_layer: int, tp_degree: int):
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.tp_degree = tp_degree
        self.num_layers = end_layer - start_layer + 1
    
    def __repr__(self):
        return f"Stage(layers={self.start_layer}-{self.end_layer}, TP={self.tp_degree})"


class PhaseSchedule:
    def __init__(self, stages: List[StageConfig], phase_name: str = "phase"):
        self.stages = stages
        self.phase_name = phase_name
        self.pp_stages = len(stages)
        self.world_size = sum(s.tp_degree for s in stages)
    
    def validate(self, total_layers: int):
        if not self.stages:
            raise ValueError(f"{self.phase_name}: Empty schedule")
        
        # Check layer continuity and coverage
        expected_start = 0
        for i, stage in enumerate(self.stages):
            if stage.start_layer != expected_start:
                raise ValueError(
                    f"{self.phase_name} stage {i}: Expected start layer {expected_start}, "
                    f"got {stage.start_layer}"
                )
            if stage.end_layer < stage.start_layer:
                raise ValueError(
                    f"{self.phase_name} stage {i}: end_layer ({stage.end_layer}) < "
                    f"start_layer ({stage.start_layer})"
                )
            if stage.tp_degree < 1:
                raise ValueError(
                    f"{self.phase_name} stage {i}: TP degree must be >= 1, got {stage.tp_degree}"
                )
            expected_start = stage.end_layer + 1
        
        # Check total coverage
        last_stage = self.stages[-1]
        if last_stage.end_layer != total_layers - 1:
            raise ValueError(
                f"{self.phase_name}: Last stage ends at layer {last_stage.end_layer}, "
                f"but model has {total_layers} layers (0-{total_layers-1})"
            )
    
    def get_tp_list(self) -> List[int]:
        return [s.tp_degree for s in self.stages]
    
    def __repr__(self):
        return f"{self.phase_name}Schedule(stages={self.pp_stages}, world_size={self.world_size})"


def parse_schedule(schedule_str: str, phase_name: str = "phase") -> PhaseSchedule:
    if not schedule_str or not schedule_str.strip():
        raise ValueError(f"{phase_name}: Empty schedule string")
    
    stages = []
    stage_specs = [s.strip() for s in schedule_str.split(',')]
    
    for i, spec in enumerate(stage_specs):
        try:
            # Parse "start-end:tp"
            if ':' not in spec:
                raise ValueError(f"Missing ':' separator")
            
            layer_range, tp_str = spec.split(':', 1)
            
            if '-' not in layer_range:
                raise ValueError(f"Missing '-' in layer range")
            
            start_str, end_str = layer_range.split('-', 1)
            
            start_layer = int(start_str)
            end_layer = int(end_str)
            tp_degree = int(tp_str)
            
            stages.append(StageConfig(start_layer, end_layer, tp_degree))
            
        except ValueError as e:
            raise ValueError(
                f"{phase_name} stage {i}: Invalid format '{spec}'. "
                f"Expected 'start-end:tp' (e.g., '0-5:2'). Error: {e}"
            )
    
    return PhaseSchedule(stages, phase_name)




def get_model_layer_counts(model_name: str) -> Tuple[int, int]:
    model_lower = model_name.lower()
    if 'small' in model_lower:
        return 6, 6
    elif 'large' in model_lower:
        return 24, 24
    elif '3b' in model_lower or '11b' in model_lower:
        return 24, 24
    else:  # base or unknown
        return 12, 12


def _hybrid_worker(rank: int, world_size: int, master_addr: str, master_port: int,
                   model_path: str, input_text: str,
                   enc_schedule: PhaseSchedule, dec_schedule: PhaseSchedule,
                   max_new_tokens: int, fixed_output_length: bool, out_path: str):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    
    from phase_aware_inference.models.t5_hybrid_flexible import run_flexible_hybrid_inference
    
    text, timings = run_flexible_hybrid_inference(
        model_path=model_path,
        input_text=input_text,
        enc_schedule=enc_schedule,
        dec_schedule=dec_schedule,
        max_new_tokens=max_new_tokens,
        fixed_output_length=fixed_output_length,
    )
    
    enc_world_size = enc_schedule.world_size
    if rank == enc_world_size:
        import json
        Path(out_path).write_text(json.dumps({"text": text, "timings": timings}, indent=2))


def print_schedule_summary(enc_schedule: PhaseSchedule, dec_schedule: PhaseSchedule):
    print("\n" + "="*70)
    print("PP×TP CONFIGURATION")
    print("="*70)
    
    print(f"\nENCODER ({enc_schedule.pp_stages} PP stages, {enc_schedule.world_size} total ranks):")
    enc_rank_offset = 0
    for i, stage in enumerate(enc_schedule.stages):
        rank_range = f"{enc_rank_offset}-{enc_rank_offset + stage.tp_degree - 1}"
        print(f"  Stage {i}: Layers {stage.start_layer}-{stage.end_layer:2d} | "
              f"TP={stage.tp_degree} | Ranks {rank_range}")
        enc_rank_offset += stage.tp_degree
    
    print(f"\nDECODER ({dec_schedule.pp_stages} PP stages, {dec_schedule.world_size} total ranks):")
    dec_rank_offset = enc_schedule.world_size
    for i, stage in enumerate(dec_schedule.stages):
        rank_range = f"{dec_rank_offset}-{dec_rank_offset + stage.tp_degree - 1}"
        print(f"  Stage {i}: Layers {stage.start_layer}-{stage.end_layer:2d} | "
              f"TP={stage.tp_degree} | Ranks {rank_range}")
        dec_rank_offset += stage.tp_degree
    
    print(f"\nTOTAL WORLD SIZE: {enc_schedule.world_size + dec_schedule.world_size} processes")
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Flexible Hybrid PP×TP Distributed Inference for T5",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:

  1. Flexible per-stage TP (new format):
     python -m phase_aware_inference.run_distributed_inference \\
       --model-name google/flan-t5-base \\
       --input-text "Summarize: LLMs are powerful but costly." \\
       --enc-schedule "0-5:2,6-11:4" \\
       --dec-schedule "0-5:4,6-11:2" \\
       --max-new-tokens 32
  
  2. Pure tensor parallelism (single stage):
     python -m phase_aware_inference.run_distributed_inference \\
       --model-name google/flan-t5-base \\
       --input-text "Test" \\
       --enc-schedule "0-11:8" \\
       --dec-schedule "0-11:8"
  
  3. Pure pipeline parallelism (TP=1 per stage):
     python -m phase_aware_inference.run_distributed_inference \\
       --model-name google/flan-t5-base \\
       --input-text "Test" \\
       --enc-schedule "0-2:1,3-5:1,6-8:1,9-11:1" \\
       --dec-schedule "0-2:1,3-5:1,6-8:1,9-11:1"
        """
    )
    
    parser.add_argument("--model-name", required=True,
                       help="HF repo id (e.g. google/flan-t5-base) or local directory")
    parser.add_argument("--input-text", required=True,
                       help="Input text to process")
    
    parser.add_argument("--enc-schedule", required=True,
                       help="Encoder schedule: 'start-end:tp,start-end:tp,...' "
                            "(e.g., '0-5:2,6-11:4')")
    parser.add_argument("--dec-schedule", required=True,
                       help="Decoder schedule: 'start-end:tp,start-end:tp,...' "
                            "(e.g., '0-5:4,6-11:2')")
    
    parser.add_argument("--max-new-tokens", type=int, default=32,
                       help="Maximum tokens to generate")
    parser.add_argument("--fixed-output-length", action="store_true",
                       help="Ignore EOS and generate exactly max_new_tokens")
    
    args = parser.parse_args()
    
    # Get model layer counts
    enc_layers, dec_layers = get_model_layer_counts(args.model_name)
    
    # Parse schedules
    try:
        enc_schedule = parse_schedule(args.enc_schedule, "Encoder")
        dec_schedule = parse_schedule(args.dec_schedule, "Decoder")
        
        # Validate against model layer counts
        enc_schedule.validate(enc_layers)
        dec_schedule.validate(dec_layers)
            
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Calculate world size
    world_size = enc_schedule.world_size + dec_schedule.world_size
    
    # Print configuration
    print_schedule_summary(enc_schedule, dec_schedule)
    
    # Resolve model path
    model_dir = ensure_model_available(args.model_name)
    
    # Check if we're already in a distributed environment
    rank_env = os.environ.get("RANK")
    world_size_env = os.environ.get("WORLD_SIZE")
    
    if rank_env is not None and world_size_env is not None:
        # Already in distributed mode (e.g., launched with torchrun)
        rank = int(rank_env)
        ws = int(world_size_env)
        
        if ws != world_size:
            print(f"Error: Launched with world_size={ws}, but need {world_size}",
                  file=sys.stderr)
            print(f"Launch with: torchrun --nproc_per_node={world_size} ...",
                  file=sys.stderr)
            sys.exit(1)
        
        master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
        master_port = int(os.environ.get("MASTER_PORT", "29500"))
        
        _hybrid_worker(
            rank, world_size, master_addr, master_port,
            str(model_dir), args.input_text,
            enc_schedule, dec_schedule,
            args.max_new_tokens, args.fixed_output_length,
            "/tmp/hybrid_out.json"
        )
        return
    
    # Local spawn mode
    import torch.multiprocessing as mp
    
    master_addr = "127.0.0.1"
    master_port = _find_free_port()
    out_path = "/tmp/hybrid_out.json"
    
    print(f"Spawning {world_size} processes locally...")
    print(f"Master: {master_addr}:{master_port}\n")
    
    ctx = mp.get_context("spawn")
    processes = []
    
    for r in range(world_size):
        p = ctx.Process(
            target=_hybrid_worker,
            args=(r, world_size, master_addr, master_port,
                  str(model_dir), args.input_text,
                  enc_schedule, dec_schedule,
                  args.max_new_tokens, args.fixed_output_length, out_path)
        )
        p.start()
        processes.append(p)
    
    # Wait for all processes
    for p in processes:
        p.join()
    

if __name__ == "__main__":
    main()