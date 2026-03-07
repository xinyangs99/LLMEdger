#!/usr/bin/env bash
set -euo pipefail
trap 'echo "[fatal] ${BASH_SOURCE[0]} line $LINENO exited $?" >&2' ERR


export MASTER_PORT="${MASTER_PORT:-29500}"
: "${WORLD_SIZE:?must set WORLD_SIZE}"
export RANK="${RANK:-${HOSTNAME##*-}}"
MASTER_SVC="${MASTER_ADDR:-${SERVICE_NAME:-llmedger-inference-0.llmedger-inference}}"
MASTER_ADDR_V4="$(getent ahostsv4 "${MASTER_SVC}" | awk '{print $1; exit}')"
if [ -z "${MASTER_ADDR_V4:-}" ]; then
  echo "[fatal] Could not resolve IPv4 for ${MASTER_SVC}" >&2
  exit 1
fi
export MASTER_ADDR="${MASTER_ADDR_V4}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export GLOO_SOCKET_WAIT_SECONDS="${GLOO_SOCKET_WAIT_SECONDS:-300}"

if [ "${RANK}" != "0" ]; then
  echo "[rank${RANK}] waiting for ${MASTER_ADDR}:${MASTER_PORT}"
  until (:</dev/tcp/${MASTER_ADDR}/${MASTER_PORT}) >/dev/null 2>&1; do sleep 1; done
fi


export HF_HOME="${HF_HOME:-/models/hf}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

mkdir -p "${HF_HOME}"
if ! (touch "${HF_HOME}/.rw_test" 2>/dev/null); then
  echo "[fatal] HF_HOME=${HF_HOME} is not writable" >&2
  exit 1
fi
rm -f "${HF_HOME}/.rw_test"


MODEL_DIR="${MODEL_DIR:-/mnt/models/t5/google__flan-t5-xxl}"
export N_WARMUP="${N_WARMUP:-10}"
export N_RUNS="${N_RUNS:-20}"
export CPU_THREADS="${CPU_THREADS:-1}"
export OMP_NUM_THREADS="$CPU_THREADS"
export MKL_NUM_THREADS="$CPU_THREADS"
export OPENBLAS_NUM_THREADS="$CPU_THREADS"
export NUMEXPR_NUM_THREADS="$CPU_THREADS"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export KMP_AFFINITY="${KMP_AFFINITY:-granularity=fine,compact,1,0}"
export KMP_BLOCKTIME="${KMP_BLOCKTIME:-0}"
export TORCH_NUM_INTEROP_THREADS="${TORCH_NUM_INTEROP_THREADS:-1}"
export PYTHONUNBUFFERED=1

echo "[rank=${RANK}] CPU_THREADS=${CPU_THREADS} WORLD_SIZE=${WORLD_SIZE}"
echo "[rank=${RANK}] MODEL_DIR=${MODEL_DIR}"


python -u - <<'PY'
import os, json, statistics
from transformers import AutoTokenizer
from phase_aware_inference.models.t5_hybrid_flexible import run_flexible_hybrid_inference

rank = int(os.environ.get("RANK", "0"))
world_size = int(os.environ.get("WORLD_SIZE", "6"))
model_path = os.environ["MODEL_DIR"]
N_WARMUP = int(os.environ.get("N_WARMUP", "10"))
N_RUNS = int(os.environ.get("N_RUNS", "20"))

tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)


class PhaseSchedule:
    """Represents a schedule for one phase (encoder or decoder)."""
    
    def __init__(self, stages: list):
        self.stages = stages
        self.pp_stages = len(stages)
        self.world_size = sum(tp for _, _, tp in stages)
    
    def get_tp_list(self):
        return [tp for _, _, tp in self.stages]
    
    @classmethod
    def from_str(cls, schedule_str: str):
        stages = []
        for part in schedule_str.split(','):
            layer_range, tp_str = part.split(':')
            start, end = map(int, layer_range.split('-'))
            tp_degree = int(tp_str)
            stages.append((start, end, tp_degree))
        return cls(stages)
    
    def __repr__(self):
        return f"PhaseSchedule(stages={self.stages}, pp={self.pp_stages}, world={self.world_size})"


def build_prompt(target_tokens, tok):
    """Build a prompt with approximately target_tokens length."""
    prompt = "Summarize: Large language models. "
    def tok_len(s):
        return int(tok(s, return_tensors="pt").input_ids.shape[1])
    while tok_len(prompt) < target_tokens:
        prompt += "Edge inference optimization. "
    while tok_len(prompt) > target_tokens and " " in prompt:
        prompt = prompt.rsplit(" ", 1)[0]
    return prompt.strip()

def summarize(xs, remove_outliers=True):
    """
    Compute statistics for a list of values.
    Always removes outliers using IQR method for consistent benchmarking.
    """
    if not xs:
        return {"mean": 0.0, "median": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "count": 0}
    
    # Remove outliers using IQR method (always enabled)
    if len(xs) >= 5:
        sorted_xs = sorted(xs)
        q1 = statistics.median(sorted_xs[:len(sorted_xs)//2])
        q3 = statistics.median(sorted_xs[(len(sorted_xs)+1)//2:])
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        xs_filtered = [x for x in xs if lower_bound <= x <= upper_bound]
        # Only use filtered if we have enough samples left
        if len(xs_filtered) >= 3:
            xs = xs_filtered
    
    return {
        "mean": round(statistics.mean(xs), 4),
        "median": round(statistics.median(xs), 4),
        "std": round(statistics.pstdev(xs), 4) if len(xs) > 1 else 0.0,
        "min": round(min(xs), 4),
        "max": round(max(xs), 4),
        "count": len(xs)
    }


if rank == 0:
    print("\n" + "="*70)
    print("GLOBAL WARMUP")
    print("="*70)
    print("Running initial warmup to stabilize JIT, caches, and network...")
    print(f"Using enc 2×2 + dec 2×1 configuration (world_size={world_size})")
    print()

warmup_prompt = build_prompt(16, tok)
enc_sched = PhaseSchedule.from_str("0-11:2,12-23:2")  # Encoder: 2 stages, TP=2 each (4 CPUs)
dec_sched = PhaseSchedule.from_str("0-11:1,12-23:1")  # Decoder: 2 stages, TP=1 each (2 CPUs)

for i in range(3):
    if rank == 0:
        print(f"Warmup iteration {i+1}/3...")
    run_flexible_hybrid_inference(
        model_path=model_path,
        input_text=warmup_prompt,
        enc_schedule=enc_sched,
        dec_schedule=dec_sched,
        max_new_tokens=16,
        fixed_output_length=True
    )

if rank == 0:
    print("✓ Global warmup complete. Starting experiments...")
    print("="*70)

# =====================================================================
# EXPERIMENT CONFIGURATIONS
# =====================================================================

configurations = [
    (
        "enc_1x4_dec_1x2",
        "0-23:4",                       # Encoder: 1 stage, TP=4 (4 CPUs)
        "0-23:2",                       # Decoder: 1 stage, TP=2 (2 CPUs)
        1, [4],                         # enc_pp, enc_tp
        1, [2]                          # dec_pp, dec_tp
    )
]

# Input/output length combinations (same as original)
io_combinations = [
    (512, 16)
]

# Storage for all results
all_results = []

for config_name, enc_schedule_str, dec_schedule_str, enc_pp, enc_tp, dec_pp, dec_tp in configurations:
    for input_len, output_len in io_combinations:
        
        if rank == 0:
            print("\n" + "="*70)
            print(f"CONFIGURATION: {config_name}")
            print(f"INPUT LENGTH: {input_len}, OUTPUT LENGTH: {output_len}")
            print("="*70)
            print("Configuration details:")
            print(f"  Encoder: PP={enc_pp}, TP={enc_tp} -> {enc_schedule_str}")
            print(f"  Decoder: PP={dec_pp}, TP={dec_tp} -> {dec_schedule_str}")
            print(f"  World size: {world_size} CPUs")
            print(f"  Input length: {input_len} tokens")
            print(f"  Output length: {output_len} tokens")
            print(f"  Model: {model_path}")
            print(f"  Warmup: {N_WARMUP} iterations")
            print(f"  Runs: {N_RUNS} iterations")
            print("="*70 + "\n")

        # Build prompt
        prompt = build_prompt(input_len, tok)
        actual_len = len(tok(prompt, return_tensors="pt").input_ids[0])

        # Parse schedules
        enc_sched = PhaseSchedule.from_str(enc_schedule_str)
        dec_sched = PhaseSchedule.from_str(dec_schedule_str)

        if rank == 0:
            print(f"Testing: {config_name}_input{input_len}_output{output_len}")
            print(f"  Actual input tokens: {actual_len}")
            print(f"  Starting warmup ({N_WARMUP} iterations)...")

        # Warmup runs
        for w in range(N_WARMUP):
            run_flexible_hybrid_inference(
                model_path=model_path,
                input_text=prompt,
                enc_schedule=enc_sched,
                dec_schedule=dec_sched,
                max_new_tokens=output_len,
                fixed_output_length=True
            )
            if rank == 0 and w == N_WARMUP - 1:
                print(f"  ✓ Warmup done")

        if rank == 0:
            print(f"  Running {N_RUNS} measurement iterations...")

        # Collect timing metrics
        timing_keys = [
            "prefill_s", "prefill_compute_s", "prefill_tp_comm_s", "prefill_pp_transfer_s",
            "decode_s", "decode_compute_s", "decode_tp_comm_s", "decode_pp_transfer_s",
            "total_s"
        ]
        timing_data = {k: [] for k in timing_keys}

        # Timed runs
        for i in range(N_RUNS):
            _, timings = run_flexible_hybrid_inference(
                model_path=model_path,
                input_text=prompt,
                enc_schedule=enc_sched,
                dec_schedule=dec_sched,
                max_new_tokens=output_len,
                fixed_output_length=True
            )
            
            for k in timing_keys:
                timing_data[k].append(timings.get(k, 0.0))

        # Store results
        result = {
            "config_name": config_name,
            "config": {
                "enc_schedule": enc_schedule_str,
                "dec_schedule": dec_schedule_str,
                "input_len": actual_len,
                "output_len": output_len,
                "enc_pp": enc_pp,
                "enc_tp": enc_tp,
                "dec_pp": dec_pp,
                "dec_tp": dec_tp
            },
            "timings": {k: summarize(timing_data[k]) for k in timing_keys}
        }
        
        all_results.append(result)

        if rank == 0:
            stats_total = summarize(timing_data['total_s'])
            stats_prefill = summarize(timing_data['prefill_s'])
            stats_decode = summarize(timing_data['decode_s'])
            
            print(f"\n  ✓ Measurement complete (n={stats_total['count']})")
            print(f"\n  Results (median):")
            print(f"    Total:   {stats_total['median']:.4f}s")
            print(f"    Prefill: {stats_prefill['median']:.4f}s ({stats_prefill['median']/stats_total['median']*100:.1f}%)")
            print(f"    Decode:  {stats_decode['median']:.4f}s ({stats_decode['median']/stats_total['median']*100:.1f}%)")
            
            print("\n  Detailed Prefill Breakdown:")
            print(f"    Compute:     {summarize(timing_data['prefill_compute_s'])['median']:.4f}s")
            print(f"    TP Comm:     {summarize(timing_data['prefill_tp_comm_s'])['median']:.4f}s")
            print(f"    PP Transfer: {summarize(timing_data['prefill_pp_transfer_s'])['median']:.4f}s")
            
            print("\n  Detailed Decode Breakdown:")
            print(f"    Compute:     {summarize(timing_data['decode_compute_s'])['median']:.4f}s")
            print(f"    TP Comm:     {summarize(timing_data['decode_tp_comm_s'])['median']:.4f}s")
            print(f"    PP Transfer: {summarize(timing_data['decode_pp_transfer_s'])['median']:.4f}s")

print(f"[info] rank {rank} finished successfully")

PY