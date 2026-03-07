from pathlib import Path
import re
import shutil
from typing import Optional, List
from pathlib import Path
import time
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


NEEDED_PATTERNS: List[str] = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "spiece.model",
    "*.safetensors",
    "*.bin",
    "*.bin.index.json",
    "generation_config.json",
]


def _safe_dir_name(model_name: str) -> str:
    return re.sub(r'[\\/:*?"<>| ]+', "__", model_name.strip())

def _has_weight_files(dirpath: Path) -> bool:
    if not dirpath.exists():
        return False
    if list(dirpath.glob("*.safetensors")):
        return True
    if (dirpath / "pytorch_model.bin").exists():
        return True
    if list(dirpath.glob("pytorch_model-*.bin")):
        return True
    if list(dirpath.glob("model-*-of-*.safetensors")):
        return True
    if (dirpath / "pytorch_model.bin.index.json").exists():
        return True
    for sub in dirpath.iterdir():
        if sub.is_dir() and _has_weight_files(sub):
            return True
    return False

def _is_present(path: Path) -> bool:
    return path.exists() and (path / "config.json").exists() and _has_weight_files(path)

def ensure_available(
    model_name: str,
    dest_dir: Path,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    force_download: bool = False,
) -> Path:
    target = dest_dir / _safe_dir_name(model_name)
    target.parent.mkdir(parents=True, exist_ok=True)

    if (not force_download) and _is_present(target):
        return target

    try:
        snapshot_download(
            repo_id=model_name,
            revision=revision,
            local_dir=str(target),
            local_dir_use_symlinks=False,
            allow_patterns=NEEDED_PATTERNS,
            token=token,
            force_download=force_download,
        )
    except HfHubHTTPError as e:
        raise RuntimeError(
            f"Failed to download '{model_name}'. Details: {e}"
        )

    # --- Cleanup: remove hidden .cache/huggingface if it exists ---
    cache_dir = target / ".cache" / "huggingface"
    if cache_dir.exists():
        try:
            shutil.rmtree(cache_dir)
            print(f"[info] Cleaned up cache directory: {cache_dir}")
        except Exception as e:
            print(f"[warn] Could not remove cache directory {cache_dir}: {e}")

    return target


# to measure the time for prefilling and decoding
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, GenerationConfig
import time, torch
from pathlib import Path

# run inference on single device
def infer_single_node(
    model_dir: Path,
    input_text: str,
    device: str = "cpu",
    max_new_tokens: int = 64,
    fixed_output_length: bool = False,
):
    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device).eval()

    enc = tok(input_text, return_tensors="pt").to(device)

    if getattr(model.config, "pad_token_id", None) is None and tok.pad_token_id is not None:
        model.config.pad_token_id = tok.pad_token_id

    with torch.inference_mode():
        # prefill
        t0 = time.perf_counter()
        encoder_outputs = model.get_encoder()(
            input_ids=enc["input_ids"],
            attention_mask=enc.get("attention_mask"),
        )
        t1 = time.perf_counter()

        # decode
        gen_common = dict(
            encoder_outputs=encoder_outputs,
            attention_mask=enc.get("attention_mask"),
            do_sample=False,
            num_beams=1,
            no_repeat_ngram_size=0,
            repetition_penalty=1.0,
            use_cache=True,
            return_dict_in_generate=True,
        )

        if fixed_output_length:
            # force ignore EOS
            out = model.generate(
                **gen_common,
                eos_token_id=None,
                min_new_tokens=max_new_tokens,
                max_new_tokens=max_new_tokens,
            )
        else:
            out = model.generate(
                **gen_common,
                max_new_tokens=max_new_tokens,
            )

        t2 = time.perf_counter()

    text = tok.decode(out.sequences[0], skip_special_tokens=True)

    new_tokens = max_new_tokens if fixed_output_length else (out.sequences.shape[1] - 1)

    timings = {
        "prefill_s": t1 - t0,
        "decode_s": t2 - t1,
        "total_s": t2 - t0,
        "new_tokens": new_tokens,
    }
    return text, timings

    




