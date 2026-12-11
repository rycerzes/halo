"""Blend a fine-tuned checkpoint back toward its base: out = base + alpha * (tuned - base), tensor by tensor.

    python blend.py BASE_DIR TUNED_DIR OUT_DIR ALPHA

Streams one shard of the tuned checkpoint at a time (each tensor read from both, blended in float32 on the GPU when
there is one, written in the tuned tensor's dtype), so memory stays at about one shard. The output keeps the tuned
checkpoint's keys, shards and index, and copies its config, tokenizer and chat template. Keys only the base has (the
MTP layers, which the tuned save drops) stay out, as in the tuned checkpoint. Same as Halo's `task_arithmetic` merge
(`scripts/after_training/merge_models.py`) with one model at weight ALPHA, written to run in the vLLM image.
"""

# ruff: noqa: T201  (a CLI prints its progress)

import json
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main(base_dir: str, tuned_dir: str, out_dir: str, alpha: float) -> None:
    base, tuned, out = Path(base_dir), Path(tuned_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    base_map = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    tuned_index = json.loads((tuned / "model.safetensors.index.json").read_text())
    shards = sorted(set(tuned_index["weight_map"].values()))
    opened = {}
    t0 = time.time()
    changed = 0
    for shard in shards:
        tensors = {}
        with safe_open(tuned / shard, framework="pt", device="cpu") as f:
            for key in f.keys():  # noqa: SIM118  (safe_open has keys(), not iteration)
                t = f.get_tensor(key)
                bfile = base_map[key]
                if bfile not in opened:
                    opened[bfile] = safe_open(base / bfile, framework="pt", device="cpu")
                b = opened[bfile].get_tensor(key)
                if b.shape != t.shape:
                    raise SystemExit(f"shape mismatch at {key}: base {tuple(b.shape)} tuned {tuple(t.shape)}")
                tb, bb = t.to(dev, torch.float32), b.to(dev, torch.float32)
                changed += int(not torch.equal(tb, bb))
                tensors[key] = (bb + alpha * (tb - bb)).to(t.dtype).cpu()
        save_file(tensors, out / shard, metadata={"format": "pt"})
        print(f"{shard}: {len(tensors)} tensors, {time.time() - t0:.0f}s", flush=True)
    (out / "model.safetensors.index.json").write_text(json.dumps(tuned_index, indent=2))
    for p in tuned.iterdir():
        keep = p.suffix in {".json", ".jinja", ".txt", ".model", ".py"} and "trainer_state" not in p.name
        if keep and p.is_file() and not p.name.startswith("model-") and p.name != "model.safetensors.index.json":
            shutil.copy2(p, out / p.name)
    print(
        f"alpha {alpha}: {len(tuned_index['weight_map'])} tensors, {changed} differ from base, {time.time() - t0:.0f}s"
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]))
