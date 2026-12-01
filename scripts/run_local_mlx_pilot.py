"""Local Apple Silicon MLX Runner (V2.0 Unconfounded 4-bit Parity, .jsonl.gz, step_trace)."""
import argparse
import gzip
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import List, Optional, Set

import mlx.core as mx
import numpy as np
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def shannon_entropy_fp64(logits_1d: np.ndarray) -> float:
    logits = np.asarray(logits_1d, dtype=np.float64)
    logits = logits[np.isfinite(logits)]
    if len(logits) == 0:
        return 0.0
    shifted = logits - np.max(logits)
    probs = np.exp(shifted)
    denom = float(np.sum(probs))
    if denom <= 0.0:
        return 0.0
    probs /= denom
    probs = probs[probs > 0.0]
    return float(-np.sum(probs * np.log(probs)))


def _open_read_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _open_append_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "at", encoding="utf-8")
    return path.open("a", encoding="utf-8")


def _load_subset_ids(path_str: Optional[str]) -> Set[str]:
    if not path_str:
        return set()
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Subset IDs file not found: {path_str}")
    payload = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return set(str(x) for x in payload)
    if isinstance(payload, dict) and "sample_ids" in payload:
        return set(str(x) for x in payload["sample_ids"])
    raise ValueError(f"Unsupported subset IDs JSON schema in {path_str}")


def build_prompt(tokenizer, item: dict) -> str:
    """Wrap item['prompt'] verbatim with identical native chat template as BF16."""
    user_msg = item.get("prompt")
    if not user_msg:
        user_msg = (
            "Read the following text carefully and answer the question using only the provided text. "
            "If the text contains conflicting values, explicitly state that there is a conflict.\n\n"
            f"Text:\n{item['context']}\n\nQuestion: {item['question']}\nDirect Answer:"
        )
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
    return user_msg


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    parser = argparse.ArgumentParser(description="Local Apple Silicon MLX Runner (V2.0 Parity).")
    parser.add_argument("--model", type=str, default="mlx-community/Llama-3.2-3B-Instruct-4bit")
    parser.add_argument("--input-jsonl", type=str, default="data/processed/pccp_v2_llama3.jsonl.gz")
    parser.add_argument("--output-jsonl", type=str, default="outputs/mlx_llama3_2_3b_v2_420.jsonl.gz")
    parser.add_argument("--subset-ids", type=str, default="data/processed/mlx_420_parity_ids.json")
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Loading {args.model} via mlx-lm (HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')})...")
    model, tokenizer = load(args.model)
    sampler = make_sampler(temp=0.0)

    in_path = Path(args.input_jsonl)
    if not in_path.exists():
        raise FileNotFoundError(f"Missing input file: {args.input_jsonl}")
    with _open_read_text(in_path) as f_in:
        prompts: List[dict] = [json.loads(line) for line in f_in if line.strip()]

    if args.subset_ids:
        keep_ids = _load_subset_ids(args.subset_ids)
        prompts = [p for p in prompts if p["sample_id"] in keep_ids]
    else:
        rng = random.Random(args.seed)
        rng.shuffle(prompts)

    if args.max_samples >= 0:
        prompts = prompts[: args.max_samples]

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids: Set[str] = set()
    if out_path.exists():
        with _open_read_text(out_path) as f_done:
            for line in f_done:
                if line.strip():
                    done_ids.add(json.loads(line)["sample_id"])

    pending = [p for p in prompts if p["sample_id"] not in done_ids]
    print(f"MLX parity slice: total={len(prompts)}, done={len(done_ids)}, remaining={len(pending)}")
    if not pending:
        return

    t0 = time.time()
    with _open_append_text(out_path) as f_out:
        for idx, item in enumerate(pending, start=1):
            full_prompt = build_prompt(tokenizer, item)
            step_trace = []
            text_chunks: List[str] = []
            min_margin = float("inf")
            max_entropy_top50 = 0.0
            max_full_vocab_entropy = 0.0
            nlls: List[float] = []

            for resp in stream_generate(
                model,
                tokenizer,
                prompt=full_prompt,
                max_tokens=args.max_tokens,
                sampler=sampler,
            ):
                tid = int(resp.token)
                text_chunks.append(resp.text)
                lp = np.array(resp.logprobs.astype(mx.float32), dtype=np.float64)
                finite_lp = lp[np.isfinite(lp)]
                if len(finite_lp) < 2:
                    m_t, h_t, full_h_t, tok_nll = 0.0, 0.0, 0.0, 0.0
                else:
                    top50 = np.sort(finite_lp)[-50:][::-1]
                    m_t = float(top50[0] - top50[1])
                    h_t = shannon_entropy_fp64(top50)
                    probs_full = np.exp(finite_lp)
                    probs_full = probs_full[probs_full > 0.0]
                    full_h_t = float(-np.sum(probs_full * np.log(probs_full)))
                    tok_nll = float(-lp[tid]) if (0 <= tid < len(lp) and np.isfinite(lp[tid])) else 0.0

                tok_str = tokenizer.decode([tid], skip_special_tokens=False)
                min_margin = min(min_margin, m_t)
                max_entropy_top50 = max(max_entropy_top50, h_t)
                max_full_vocab_entropy = max(max_full_vocab_entropy, full_h_t)
                nlls.append(tok_nll)
                step_trace.append({
                    "token_id": tid,
                    "token_str": tok_str,
                    "top2_margin": round(m_t, 5),
                    "top50_entropy": round(h_t, 5),
                    "token_nll": round(tok_nll, 5),
                })

            if not step_trace:
                min_margin = 0.0

            greedy_text = "".join(text_chunks).strip()
            rec = {
                "sample_id": item["sample_id"],
                "entity_id": item["entity_id"],
                "split": item.get("split"),
                "domain": item.get("domain", "flores_plus"),
                "part_tag": item.get("part_tag", "core"),
                "relation": item.get("relation", "founded_year"),
                "lang_a": item.get("lang_a"),
                "lang_b": item.get("lang_b"),
                "val_a": item.get("val_a"),
                "val_b": item.get("val_b"),
                "val_a_aliases": item.get("val_a_aliases", []),
                "val_b_aliases": item.get("val_b_aliases", []),
                "target_len": item.get("target_len", 1000),
                "Lq": item["Lq"],
                "c": item["c"],
                "mode": item["mode"],
                "order": item["order"],
                "wrapper_mode": item.get("wrapper_mode", "native"),
                "step_trace": step_trace,
                "seq_mean_nll": round(float(np.mean(nlls)) if nlls else 0.0, 6),
                "first_margin_top2": step_trace[0]["top2_margin"] if step_trace else 0.0,
                "first_entropy_top50": step_trace[0]["top50_entropy"] if step_trace else 0.0,
                "margin_top2": float(min_margin),
                "entropy_top50": float(max_entropy_top50),
                "full_vocab_entropy": float(max_full_vocab_entropy),
                "greedy_text": greedy_text,
            }
            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f_out.flush()

            if idx % 25 == 0:
                mx.clear_cache()
                time.sleep(1)
                print(f"[{idx}/{len(pending)}] elapsed={time.time() - t0:.1f}s")

    mx.clear_cache()
    print(f"Completed {len(pending)} samples -> {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
