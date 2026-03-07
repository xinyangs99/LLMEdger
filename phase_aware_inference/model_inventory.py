import os
import re
from pathlib import Path
from importlib import import_module
from typing import Optional
import yaml
from transformers import AutoConfig


# Base inventory dir (override via env)
BASE_INVENTORY_DIR = Path(
    os.environ.get("MODEL_INVENTORY_DIR", "model_weights")
).resolve()

def _is_local_model_dir(name_or_path: str | Path) -> bool:
    p = Path(name_or_path)
    return p.exists() and (p / "config.json").exists()

def _resolve_type_from_local(local_dir: Path, explicit_type: Optional[str]) -> str:
    if explicit_type:
        return explicit_type.lower()
    try:
        cfg = AutoConfig.from_pretrained(local_dir)
        mt = (getattr(cfg, "model_type", "") or "").lower()
        if mt.startswith("t5"):
            return "t5"
        if mt:
            return mt
    except Exception:
        pass
    return _resolve_model_type(str(local_dir), None)


def _safe_dir_name(model_name: str) -> str:
    # 'google/flan-t5-base' -> 'google__flan-t5-base'
    return re.sub(r'[\\/:*?"<>| ]+', "__", model_name.strip())

def _model_summary_dir() -> Path:
    # e.g. project_root/model_summary
    d = Path("model_summary").resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _detect_model_type(model_name: str) -> Optional[str]:
    name = model_name.lower()
    if "t5" in name:         
        return "t5"
    return None

def _resolve_model_type(model_name: str, model_type: Optional[str]) -> str:
    if model_type:
        return model_type.lower()
    detected = _detect_model_type(model_name)
    if not detected:
        raise ValueError(
            f"Cannot infer model type from '{model_name}'. "
            "Pass --model-type explicitly (e.g., --model-type t5)."
        )
    return detected

def _model_root_dir(model_type: str) -> Path:
    return BASE_INVENTORY_DIR / model_type

def local_model_path(model_name: str, model_type: str) -> Path:
    return _model_root_dir(model_type) / _safe_dir_name(model_name)


def _load_model_module(model_type: str):
    try:
        return import_module(f".models.{model_type}", package=__package__)
    except ModuleNotFoundError as e:
        raise RuntimeError(
            f"No module found for model_type='{model_type}'. "
            f"Expected '{__package__}.models.{model_type}' with ensure_available() and infer()."
        ) from e


def _structure_from_config(cfg, explicit_type: Optional[str]) -> dict:
    mt = explicit_type or getattr(cfg, "model_type", None)
    if (mt or "").lower().startswith("t5"):
        return {
            "model_type": getattr(cfg, "model_type", "t5"),
            "arch": (getattr(cfg, "architectures", ["T5ForConditionalGeneration"]) or ["T5ForConditionalGeneration"])[0],
            "num_encoder_layers": getattr(cfg, "num_layers", None),          # T5Config.num_layers
            "num_decoder_layers": getattr(cfg, "num_decoder_layers", None),  # T5Config.num_decoder_layers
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


    return {
        "model_type": getattr(cfg, "model_type", None),
        "arch": (getattr(cfg, "architectures", [None]) or [None])[0],
        "hidden_size": getattr(cfg, "hidden_size", getattr(cfg, "d_model", None)),
        "num_attention_heads": getattr(cfg, "num_attention_heads", getattr(cfg, "num_heads", None)),
        "intermediate_size": getattr(cfg, "intermediate_size", getattr(cfg, "d_ff", None)),
        "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
        "vocab_size": getattr(cfg, "vocab_size", None),
        "max_position_embeddings": getattr(cfg, "max_position_embeddings", getattr(cfg, "n_positions", None)),
    }


def ensure_model_available(
    model_name: str,
    model_type: Optional[str] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    force_download: bool = False,
) -> Path:
    if _is_local_model_dir(model_name):
        local_dir = Path(model_name).resolve()
        mtype = _resolve_type_from_local(local_dir, model_type)
        try:
            cfg = AutoConfig.from_pretrained(local_dir)
            struct = _structure_from_config(cfg, mtype)
            summary_dir = _model_summary_dir()
            out_yaml = summary_dir / f"{_safe_dir_name(str(local_dir))}_structure.yaml"
            with open(out_yaml, "w") as f:
                yaml.safe_dump(struct, f, sort_keys=False)
            print(f"[info] Model structure YAML written to: {out_yaml}")
        except Exception as e:
            print(f"[warn] Could not generate structure YAML: {e}")
        return local_dir
    
    mtype = _resolve_model_type(model_name, model_type)
    mod = _load_model_module(mtype)
    root = _model_root_dir(mtype)
    root.mkdir(parents=True, exist_ok=True)

    local_dir = Path(mod.ensure_available(
        model_name=model_name,
        dest_dir=root,
        revision=revision,
        token=token,
        force_download=force_download,
    )).resolve()

    try:
        cfg = AutoConfig.from_pretrained(local_dir)
        struct = _structure_from_config(cfg, mtype)
        summary_dir = _model_summary_dir()
        out_yaml = summary_dir / f"{_safe_dir_name(model_name)}_structure.yaml"
        with open(out_yaml, "w") as f:
            yaml.safe_dump(struct, f, sort_keys=False)
        print(f"[info] Model structure YAML written to: {out_yaml}")
    except Exception as e:
        print(f"[warn] Could not generate structure YAML: {e}")

    return local_dir


def infer_from_inventory(
    model_name: str,
    model_type: Optional[str],
    model_dir: Path,
    input_text: str,
    max_new_tokens: int = 64,
    tp: int = 1,
    pp: int = 1,
    fixed_output_length: bool = False,
):
    print(f"[info] Requested parallelism -> TP: {tp}, PP: {pp}")

    # Prefer resolving type from the actual local dir (has config)
    if _is_local_model_dir(model_dir):
        mtype = _resolve_type_from_local(model_dir, model_type)
    else:
        mtype = _resolve_model_type(model_name, model_type)

    mod = _load_model_module(mtype)

    if (tp == 1) and (pp == 1):
        print(f"Running in Single Device Mode -> TP: {tp}, PP: {pp}")
        text, timings = mod.infer_single_node(
            model_dir=model_dir,
            input_text=input_text,
            max_new_tokens=max_new_tokens,
            fixed_output_length=fixed_output_length,
        )
        return text, timings
    else:
        print(f"Running in Distributed Mode -> TP: {tp}, PP: {pp}")

