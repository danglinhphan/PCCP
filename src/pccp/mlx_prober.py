"""Single-pass MLX prober for 4-bit/FP16 inference with JSONL checkpointing & thermal sleep."""
import json
import time
from pathlib import Path
from typing import Dict, Any, Iterable
import numpy as np

try:
    import mlx.core as mx
    from mlx_lm import load, generate
except ImportError:
    mx = None
    load = None
    generate = None


class MLXSinglePassProber:
    """Wrapper around mlx-lm for 1-pass greedy output + top-k logit extraction."""

    def __init__(self, model_id: str, clear_cache_every: int = 50, thermal_sleep_every: int = 25, thermal_sleep_sec: int = 5):
        if load is None:
            raise RuntimeError("mlx-lm is required for MLXSinglePassProber.")
        self.model_id = model_id
        self.model, self.tokenizer = load(model_id)
        self.clear_cache_every = clear_cache_every
        self.thermal_sleep_every = thermal_sleep_every
        self.thermal_sleep_sec = thermal_sleep_sec

    def probe_stream(self, samples: Iterable[Dict[str, Any]], out_jsonl: str, top_k: int = 50) -> None:
        out_path = Path(out_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        done_ids = set()
        if out_path.exists():
            with out_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        done_ids.add(json.loads(line)["sample_id"])

        with out_path.open("a", encoding="utf-8") as f_out:
            for idx, item in enumerate(samples, start=1):
                if item["sample_id"] in done_ids:
                    continue
                prompt_ids = self.tokenizer.encode(item["prompt"])
                logits = self.model(mx.array([prompt_ids]))[0, -1, :]
                logits_np = np.array(logits, dtype=np.float64)
                top_idx = np.argpartition(logits_np, -top_k)[-top_k:]
                top_logits = np.sort(logits_np[top_idx])[::-1].tolist()
                greedy_text = generate(self.model, self.tokenizer, prompt=item["prompt"], max_tokens=24, verbose=False)

                rec = {
                    "sample_id": item["sample_id"],
                    "greedy_text": greedy_text,
                    "top_k_logits": top_logits,
                }
                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f_out.flush()

                if idx % self.clear_cache_every == 0 and mx is not None:
                    mx.clear_cache()
                if idx % self.thermal_sleep_every == 0:
                    time.sleep(self.thermal_sleep_sec)
