import os, re, sys, argparse, yaml
from pathlib import Path
from huggingface_hub import snapshot_download, login
from transformers import AutoConfig

# All supported models
ALL_MODELS = [
    "t5-small", "t5-base", "t5-large", "t5-3b", "t5-11b",
    "google/flan-t5-small", "google/flan-t5-base", "google/flan-t5-large",
    "google/flan-t5-xl", "google/flan-t5-xxl",
]


def safe_name(name: str) -> str:
    return re.sub(r'[\\/:*?"<>| ]+', "__", name.strip())

def ensure_env_defaults(inventory: Path):
    os.environ.setdefault("HF_HOME", str(inventory / ".hf"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(inventory / ".hf" / "cache"))

def structure_from_config(cfg):
    mt = getattr(cfg, "model_type", None)
    if (mt or "").lower().startswith("t5"):
        return {
            "model_type": getattr(cfg, "model_type", "t5"),
            "arch": (getattr(cfg, "architectures", ["T5ForConditionalGeneration"]) or ["T5ForConditionalGeneration"])[0],
            "num_encoder_layers": getattr(cfg, "num_layers", None),
            "num_decoder_layers": getattr(cfg, "num_decoder_layers", None),
            "hidden_size": getattr(cfg, "d_model", None),
            "num_attention_heads": getattr(cfg, "num_heads", None),
            "ffn_dim": getattr(cfg, "d_ff", None),
            "vocab_size": getattr(cfg, "vocab_size", None),
            "max_position_embeddings": getattr(cfg, "n_positions", None),
            "dropout_rate": getattr(cfg, "dropout_rate", None),
            "layer_norm_epsilon": getattr(cfg, "layer_norm_epsilon", None),
            "d_kv": getattr(cfg, "d_kv", None),
            "tie_word_embeddings": getattr(cfg, "tie_word_embeddings", None),
        }
    return {"model_type": getattr(cfg, "model_type", None)}

def write_summary_yaml(cfg, model_name: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{safe_name(model_name)}_structure.yaml"
    with open(out_path, "w") as f:
        yaml.safe_dump(structure_from_config(cfg), f, sort_keys=False)
    print(f"[info] Wrote YAML: {out_path}")

def download_model(model_name: str, inventory: Path, summary_dir: Path, ignore_patterns=["*.msgpack"], token=None):
    dest = inventory / "t5" / safe_name(model_name)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "config.json").exists():
        print(f"[skip] {model_name} already present at {dest}")
    else:
        print(f"[dl] Downloading {model_name} -> {dest}")
        if token:
            try: login(token=token, add_to_git_credential=False)
            except Exception as e: print(f"[warn] HF login failed: {e}")
        snapshot_download(
            repo_id=model_name,
            local_dir=str(dest),
            local_dir_use_symlinks=False,
            ignore_patterns=ignore_patterns,
        )
        print(f"[ok] {model_name} at {dest}")
    cfg = AutoConfig.from_pretrained(dest)
    write_summary_yaml(cfg, model_name, summary_dir)

def main():
    ap = argparse.ArgumentParser(description="Download T5-family model weights and write structure YAMLs.")
    ap.add_argument("--model", type=str, help="Specific model name to download (e.g. google/flan-t5-base)")
    ap.add_argument("--all", action="store_true", help="Download all T5-family models")
    ap.add_argument("--inventory-dir", default=os.environ.get("MODEL_INVENTORY_DIR", "model_weights"),
                    help="Directory for model weights (default: ./model_weights or env var)")
    ap.add_argument("--summary-dir", default="model_summary", help="Local folder for YAML summaries")
    args = ap.parse_args()

    if not args.all and not args.model:
        print("Please specify either --model <name> or --all")
        sys.exit(1)

    inventory = Path(args.inventory_dir).resolve()
    ensure_env_defaults(inventory)
    (inventory / "t5").mkdir(parents=True, exist_ok=True)
    summary_dir = Path(args.summary_dir).resolve()

    token = os.environ.get("HF_TOKEN")
    targets = ALL_MODELS if args.all else [args.model]

    print(f"[info] Inventory dir: {inventory}")
    print(f"[info] Summary dir: {summary_dir}")
    print(f"[info] Models: {targets}\n")

    for m in targets:
        try:
            download_model(m, inventory, summary_dir, token=token)
        except Exception as e:
            print(f"[error] Failed to download {m}: {e}")

if __name__ == "__main__":
    main()
