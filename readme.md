# LLMEdger

LLMEdger: Phase-Aware Model Parallelism Scheduler for LLM Inference on Edge

Distributed inference optimization system for large language models using phase-aware scheduling with hybrid pipeline parallelism (PP) and tensor parallelism (TP).

## Environment Setup

Create the conda environment:
```bash
conda env create -f environment.yml
conda activate llmedger
```

## Schedule Configuration

The `--enc-schedule` and `--dec-schedule` parameters define how encoder and decoder layers are distributed across devices using the format: `layer_range:tp_degree`.

### Schedule Format
```
<start_layer>-<end_layer>:<tp_degree>[,<start_layer>-<end_layer>:<tp_degree>...]
```

- **Layer range**: `start-end` (inclusive layer indices)
- **TP degree**: Number of devices for tensor parallelism
- **Multiple stages**: Separate with commas for pipeline parallelism

### Examples

**Single stage (TP only):**
```bash
--enc-schedule "0-23:4"  # All 24 encoder layers on 4 devices (TP=4)
--dec-schedule "0-23:2"  # All 24 decoder layers on 2 devices (TP=2)
# Total: 4 encoder + 2 decoder = 6 devices
```

**Multiple stages (PP + TP):**
```bash
--enc-schedule "0-11:2,12-23:2"  # 2 PP stages, each with TP=2 (4 devices)
--dec-schedule "0-11:1,12-23:1"  # 2 PP stages, each with TP=1 (2 devices)
# Total: 4 encoder + 2 decoder = 6 devices
```

**Flexible hybrid (different TP per stage):**
```bash
--enc-schedule "0-11:4,12-23:2"  # Stage 0: TP=4, Stage 1: TP=2 (6 devices)
--dec-schedule "0-23:2"          # Single stage: TP=2 (2 devices)
# Total: 6 encoder + 2 decoder = 8 devices
```


### Local Testing (Multi-Process)

Test the system locally using PyTorch distributed with multiple processes:
```bash
python -m phase_aware_inference.infer \
  --model-name google/flan-t5-base \
  --input-text "Summarize: Large Language Models are powerful but costly to run." \
  --enc-schedule "0-11:2" \
  --dec-schedule "0-11:2" \
  --max-new-tokens 32
```

If you want to fix the output length
```bash
python -m phase_aware_inference.infer \
  --model-name google/flan-t5-base \
  --input-text "Summarize: Large Language Models are powerful but costly to run." \
  --enc-schedule "0-11:2" \
  --dec-schedule "0-11:2"  --max-new-tokens 32 --fixed-output-length
```

> **Note:** This local testing mode spawns processes on a single machine for development and debugging. For realistic edge computing emulation with distributed nodes, deploy on Kubernetes using the configurations in `k8s/`.

## Kubernetes Deployment

### Step 1: Create Namespace
```bash
kubectl create namespace your-namespace
```

### Step 2: Create Storage
```bash
kubectl apply -f pvc-models.yaml
```

### Step 3: Download Model (One-time)
```bash
kubectl apply -f download-weights.yaml
```

### Step 4: Create Launch Script ConfigMap
```bash
kubectl create configmap llmedger-launch \
  --from-file=launch.sh \
  -n your-namespace
```

### Step 5: Deploy Inference
```bash
kubectl apply -f cluster.yaml
```

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{shen2026llmedger,
  title={LLMEdger: Phase-Aware Model Parallelism Scheduler for LLM Inference on Edge},
  author={Shen, Xinyang and Mashayekhy, Lena},
  booktitle={IEEE International Conference on Fog and Edge Computing (ICFEC)},
  year={2026},
  note={Accepted}
}
```