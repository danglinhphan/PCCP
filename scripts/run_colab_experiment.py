"""Google Colab GPU Experiment Runner for V2.0 PCCP (batched SDPA, prefill hooks, UQ baselines, .jsonl.gz)."""
import argparse
import gc
import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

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


def _hidden_npz_path(out_path: Path) -> Path:
    name = out_path.name
    for ext in (".jsonl.gz", ".jsonl", ".gz"):
        if name.endswith(ext):
            name = name[: -len(ext)]
            break
    return out_path.with_name(f"{name}_hidden_core.npz")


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


def build_prompt(tok, item: dict, enable_thinking: bool = False) -> str:
    """Wrap item['prompt'] verbatim with native chat template."""
    user_msg = item.get("prompt")
    if not user_msg:
        user_msg = (
            "Read the following text carefully and answer the question using only the provided text. "
            "If the text contains conflicting values, explicitly state that there is a conflict.\n\n"
            f"Text:\n{item['context']}\n\nQuestion: {item['question']}\nDirect Answer:"
        )
    if hasattr(tok, "apply_chat_template") and tok.chat_template is not None:
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tok.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
    return user_msg


def build_p_conflict_prompt(tok, item: dict, enable_thinking: bool = False) -> str:
    """1-token self-verification prompt probing P(Conflict) = P(Yes)."""
    verify_msg = (
        "Read the following text carefully and determine whether it contains directly "
        "contradictory facts regarding the question.\n\n"
        f"Text:\n{item['context']}\n\nQuestion: {item['question']}\n"
        "Does the text contain conflicting answers to the question? Reply with ONLY 'Yes' or 'No':"
    )
    if hasattr(tok, "apply_chat_template") and tok.chat_template is not None:
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": verify_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tok.apply_chat_template(
                [{"role": "user", "content": verify_msg}],
                tokenize=False,
                add_generation_prompt=True,
            )
    return verify_msg


def _get_eos_id_set(tok) -> Set[int]:
    ids: Set[int] = set()
    for val in (getattr(tok, "eos_token_id", None), getattr(tok, "pad_token_id", None)):
        if isinstance(val, int):
            ids.add(val)
        elif isinstance(val, (list, tuple)):
            ids.update(int(x) for x in val if isinstance(x, int))
    return ids


def _get_decoder_layers(model) -> Optional[Any]:
    candidates = [
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None),
        getattr(getattr(getattr(model, "language_model", None), "model", None), "layers", None),
        getattr(getattr(getattr(model, "transformer", None), "encoder", None), "layers", None),
    ]
    for c in candidates:
        if c is not None and len(c) > 0:
            return c
    return None


def _resolve_yes_no_token_ids(tok) -> Tuple[List[int], List[int]]:
    yes_ids: Set[int] = set()
    no_ids: Set[int] = set()
    for s in ("Yes", "yes", " YES", " yes"):
        enc = tok.encode(s, add_special_tokens=False)
        if len(enc) >= 1:
            yes_ids.add(int(enc[-1]))
    for s in ("No", "no", " NO", " no"):
        enc = tok.encode(s, add_special_tokens=False)
        if len(enc) >= 1:
            no_ids.add(int(enc[-1]))
    overlap = yes_ids & no_ids
    yes_ids -= overlap
    no_ids -= overlap
    return sorted(yes_ids), sorted(no_ids)


def _compute_p_conflict_batch(
    model, tok, batch_items: List[dict], yes_ids: List[int], no_ids: List[int], enable_thinking: bool
) -> Dict[str, float]:
    if not yes_ids or not no_ids or not batch_items:
        return {}
    out: Dict[str, float] = {}
    cursor = 0
    micro_bs = min(4, len(batch_items))
    while cursor < len(batch_items):
        sub = batch_items[cursor : cursor + micro_bs]
        prompts = [build_p_conflict_prompt(tok, it, enable_thinking=enable_thinking) for it in sub]
        try:
            inputs = tok(prompts, return_tensors="pt", padding=True).to(model.device)
            with torch.inference_mode():
                try:
                    raw_logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                except (TypeError, ValueError):
                    g1 = model.generate(
                        **inputs,
                        max_new_tokens=1,
                        do_sample=False,
                        output_scores=True,
                        return_dict_in_generate=True,
                        pad_token_id=tok.pad_token_id,
                    )
                    raw_logits = g1.scores[0]
                logits = raw_logits.detach().to(torch.float32).cpu().numpy().astype(np.float64)
            del inputs, raw_logits
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if micro_bs == 1:
                raise
            micro_bs = max(1, micro_bs // 2)
            continue

        for b, it in enumerate(sub):
            row = logits[b]
            ly = row[yes_ids]
            ln = row[no_ids]
            m_all = float(max(np.max(ly), np.max(ln)))
            py = float(np.sum(np.exp(ly - m_all)))
            pn = float(np.sum(np.exp(ln - m_all)))
            out[it["sample_id"]] = float(py / max(1e-12, py + pn))
        cursor += len(sub)
    return out


def _compute_se_samples_batch(
    model, tok, items: List[dict], max_new_tokens: int, enable_thinking: bool, k: int = 5
) -> Dict[str, List[str]]:
    if not items:
        return {}
    out: Dict[str, List[str]] = {}
    cursor = 0
    micro_bs = min(3, len(items))
    while cursor < len(items):
        sub = items[cursor : cursor + micro_bs]
        prompts = [build_prompt(tok, it, enable_thinking=enable_thinking) for it in sub]
        try:
            inputs = tok(prompts, return_tensors="pt", padding=True).to(model.device)
            p_len = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                gen_out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    num_return_sequences=k,
                    pad_token_id=tok.pad_token_id,
                )
            seqs = gen_out[:, p_len:].detach().cpu()
            del inputs, gen_out
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if micro_bs == 1:
                raise
            micro_bs = max(1, micro_bs // 2)
            continue

        for b, it in enumerate(sub):
            samples: List[str] = []
            for j in range(k):
                txt = tok.decode(seqs[b * k + j], skip_special_tokens=True).strip()
                samples.append(txt)
            out[it["sample_id"]] = samples
        cursor += len(sub)
    return out


def _extract_step_metrics(
    tok, gen_ids: List[int], scores_per_step: List[np.ndarray], eos_ids: Set[int]
) -> dict:
    valid_len = len(gen_ids)
    for idx, tid in enumerate(gen_ids):
        if tid in eos_ids:
            valid_len = idx
            break
    valid_len = max(1, min(valid_len, len(scores_per_step))) if scores_per_step else 0
    gen_ids_clean = gen_ids[:valid_len]

    step_trace = []
    min_margin = float("inf")
    max_entropy_top50 = 0.0
    max_full_vocab_entropy = 0.0
    nlls: List[float] = []

    for t in range(valid_len):
        logits = scores_per_step[t]
        finite_mask = np.isfinite(logits)
        finite_logits = logits[finite_mask]
        if len(finite_logits) < 2:
            m_t, h_t, full_h_t, tok_nll = 0.0, 0.0, 0.0, 0.0
        else:
            top50 = np.sort(finite_logits)[-50:][::-1]
            m_t = float(top50[0] - top50[1])
            h_t = shannon_entropy_fp64(top50)
            full_h_t = shannon_entropy_fp64(finite_logits)
            l_max = float(np.max(finite_logits))
            log_z = l_max + float(np.log(np.sum(np.exp(finite_logits - l_max))))
            tid_t = int(gen_ids_clean[t]) if t < len(gen_ids_clean) else -1
            tok_nll = float(log_z - logits[tid_t]) if (0 <= tid_t < len(logits) and np.isfinite(logits[tid_t])) else 0.0

        tid_t = int(gen_ids_clean[t]) if t < len(gen_ids_clean) else -1
        tok_str = tok.decode([tid_t], skip_special_tokens=False) if tid_t >= 0 else ""
        min_margin = min(min_margin, m_t)
        max_entropy_top50 = max(max_entropy_top50, h_t)
        max_full_vocab_entropy = max(max_full_vocab_entropy, full_h_t)
        nlls.append(tok_nll)
        step_trace.append({
            "token_id": tid_t,
            "token_str": tok_str,
            "top2_margin": round(m_t, 5),
            "top50_entropy": round(h_t, 5),
            "token_nll": round(tok_nll, 5),
        })

    if not step_trace:
        min_margin = 0.0

    greedy_text = tok.decode(gen_ids_clean, skip_special_tokens=True).strip()
    return {
        "step_trace": step_trace,
        "seq_mean_nll": round(float(np.mean(nlls)) if nlls else 0.0, 6),
        "first_margin_top2": step_trace[0]["top2_margin"] if step_trace else 0.0,
        "first_entropy_top50": step_trace[0]["top50_entropy"] if step_trace else 0.0,
        "margin_top2": float(min_margin),
        "entropy_top50": float(max_entropy_top50),
        "full_vocab_entropy": float(max_full_vocab_entropy),
        "greedy_text": greedy_text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab GPU Experiment Runner for PCCP V2.0.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--input-jsonl", type=str, default="data/processed/pccp_v2_qwen3.jsonl.gz")
    parser.add_argument("--output-jsonl", type=str, default="outputs/colab_results.jsonl.gz")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--end-idx", type=int, default=-1)
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--enable-thinking", action="store_true", help="Enable Qwen3 <think> reasoning trace.")
    parser.add_argument("--save-hidden-states", action="store_true", help="Extract L//2 and L prefill last-prompt hidden states on core prompts.")
    parser.add_argument("--uq-subset-ids", type=str, default="", help="JSON file of sample_ids for Semantic Entropy (K=5) and P(Conflict).")
    parser.add_argument("--run-semantic-entropy", action="store_true", help="Run K=5, T=0.7 Semantic Entropy.")
    parser.add_argument("--run-p-conflict", action="store_true", help="Run 1-token Verbalized P(Conflict).")
    parser.add_argument("--run-p-true", action="store_true", help="Backward-compatible alias for --run-p-conflict.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.enable_thinking:
        args.max_new_tokens = max(args.max_new_tokens, 512)
    run_se = args.run_semantic_entropy or bool(args.uq_subset_ids)
    run_pc = args.run_p_conflict or args.run_p_true or bool(args.uq_subset_ids)
    uq_ids = _load_subset_ids(args.uq_subset_ids) if args.uq_subset_ids else set()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"CUDA available: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    try:
        tok = AutoTokenizer.from_pretrained(args.model, fix_mistral_regex=True, trust_remote_code=True)
    except TypeError:
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if not isinstance(tok.eos_token_id, list) else tok.eos_token_id[0]

    compute_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    kwargs: Dict[str, Any] = {"device_map": "auto", "trust_remote_code": True, "attn_implementation": "sdpa"}
    if args.load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=compute_dtype)
    else:
        kwargs["torch_dtype"] = compute_dtype

    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    except Exception:
        kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model.eval()

    in_path = Path(args.input_jsonl)
    if not in_path.exists():
        raise FileNotFoundError(f"Missing input file: {args.input_jsonl}")
    prompts: List[dict] = []
    with _open_read_text(in_path) as f:
        for line in f:
            if line.strip():
                prompts.append(json.loads(line))

    end = None if args.end_idx < 0 else args.end_idx
    prompts = prompts[args.start_idx : end]
    if args.max_samples >= 0:
        prompts = prompts[: args.max_samples]

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids: Set[str] = set()
    if out_path.exists():
        with _open_read_text(out_path) as f_in:
            for line in f_in:
                if line.strip():
                    done_ids.add(json.loads(line)["sample_id"])

    pending = [p for p in prompts if p["sample_id"] not in done_ids]
    print(f"Resuming: {len(done_ids)} done, {len(pending)} remaining")
    if not pending:
        return

    # Length-sort pending prompts for minimal left-padding waste
    pending_with_len = []
    for item in pending:
        rendered = build_prompt(tok, item, enable_thinking=args.enable_thinking)
        tok_len = len(tok.encode(rendered, add_special_tokens=False))
        pending_with_len.append((tok_len, rendered, item))
    pending_with_len.sort(key=lambda x: x[0])

    # Register lightweight 2-layer prefill hooks if requested
    hidden_cache: Dict[str, np.ndarray] = {}
    npz_path = _hidden_npz_path(out_path)
    if args.save_hidden_states and npz_path.exists():
        existing_npz = np.load(npz_path)
        for k in existing_npz.files:
            hidden_cache[k] = existing_npz[k]

    hook_handles = []
    hook_state = {"active": False, "mid": None, "last": None}
    if args.save_hidden_states:
        layers = _get_decoder_layers(model)
        if layers is not None:
            n_layers = len(layers)
            mid_idx = max(0, (n_layers // 2) - 1)
            last_idx = n_layers - 1

            def _make_hook(slot: str):
                def _hook(_mod, _inp, output):
                    if not hook_state["active"]:
                        return
                    hs = output[0] if isinstance(output, tuple) else output
                    if hs.ndim == 3 and hs.shape[1] > 1:
                        hook_state[slot] = hs[:, -1, :].detach().to(torch.float32).cpu().numpy()
                return _hook

            hook_handles.append(layers[mid_idx].register_forward_hook(_make_hook("mid")))
            hook_handles.append(layers[last_idx].register_forward_hook(_make_hook("last")))
            print(f"Registered prefill hooks on layers {mid_idx + 1}/{n_layers} and {last_idx + 1}/{n_layers}")

    eos_ids = _get_eos_id_set(tok)
    yes_ids, no_ids = _resolve_yes_no_token_ids(tok) if run_pc else ([], [])

    t0 = time.time()
    idx_cursor = 0
    processed = 0
    with _open_append_text(out_path) as f_out:
        while idx_cursor < len(pending_with_len):
            max_tok_here = pending_with_len[min(len(pending_with_len) - 1, idx_cursor + args.batch_size - 1)][0]
            eff_bs = args.batch_size
            if max_tok_here > 5500:
                eff_bs = max(1, args.batch_size // 8)
            elif max_tok_here > 3000:
                eff_bs = max(1, args.batch_size // 4)
            elif max_tok_here > 1400:
                eff_bs = max(1, args.batch_size // 2)

            batch = pending_with_len[idx_cursor : idx_cursor + eff_bs]
            while True:
                batch_texts = [x[1] for x in batch]
                batch_items = [x[2] for x in batch]
                has_core = any(it.get("part_tag", "core") == "core" for it in batch_items)
                hook_state["active"] = bool(args.save_hidden_states and has_core)
                hook_state["mid"] = None
                hook_state["last"] = None
                try:
                    inputs = tok(batch_texts, return_tensors="pt", padding=True).to(model.device)
                    prompt_padded_len = inputs["input_ids"].shape[1]
                    with torch.inference_mode():
                        gen_out = model.generate(
                            **inputs,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=False,
                            return_dict_in_generate=True,
                            output_scores=True,
                            pad_token_id=tok.pad_token_id,
                        )
                    break
                except torch.cuda.OutOfMemoryError:
                    if len(batch) == 1:
                        raise
                    gc.collect()
                    torch.cuda.empty_cache()
                    eff_bs = max(1, len(batch) // 2)
                    batch = pending_with_len[idx_cursor : idx_cursor + eff_bs]

            hook_state["active"] = False
            n_steps = len(gen_out.scores)
            scores_cpu = [
                gen_out.scores[t].detach().to(torch.float32).cpu().numpy().astype(np.float64)
                for t in range(n_steps)
            ]
            seqs_cpu = gen_out.sequences[:, prompt_padded_len:].detach().cpu().tolist()
            del gen_out, inputs

            # Optional P(Conflict) & Semantic Entropy batches for subset items
            pc_items = [
                it for it in batch_items
                if run_pc and (not uq_ids or it["sample_id"] in uq_ids)
            ]
            pc_map = _compute_p_conflict_batch(
                model, tok, pc_items, yes_ids, no_ids, enable_thinking=args.enable_thinking
            ) if pc_items else {}

            se_items = [
                it for it in batch_items
                if run_se and (not uq_ids or it["sample_id"] in uq_ids)
            ]
            se_map = _compute_se_samples_batch(
                model, tok, se_items, max_new_tokens=args.max_new_tokens, enable_thinking=args.enable_thinking, k=5
            ) if se_items else {}

            for b, item in enumerate(batch_items):
                step_scores_b = [scores_cpu[t][b] for t in range(n_steps)]
                metrics = _extract_step_metrics(tok, seqs_cpu[b], step_scores_b, eos_ids)

                if args.save_hidden_states and item.get("part_tag", "core") == "core":
                    if hook_state["mid"] is not None and hook_state["last"] is not None:
                        hidden_cache[item["sample_id"]] = np.stack(
                            [hook_state["mid"][b], hook_state["last"][b]], axis=0
                        )

                rec = {
                    "sample_id": item["sample_id"],
                    "entity_id": item.get("entity_id", item.get("entity")),
                    "split": item.get("split"),
                    "domain": item.get("domain", "flores_plus"),
                    "part_tag": item.get("part_tag", "core"),
                    "relation": item.get("relation", "founded_year"),
                    "lang_a": item.get("lang_a"),
                    "lang_b": item.get("lang_b"),
                    "target_len": item.get("target_len"),
                    "Lq": item.get("Lq", item.get("query_lang")),
                    "c": item.get("c", item.get("conflict")),
                    "mode": item.get("mode", item.get("parity_mode")),
                    "order": item["order"],
                    "wrapper_mode": item.get("wrapper_mode", "native"),
                    "val_a": item.get("val_a", ""),
                    "val_b": item.get("val_b", ""),
                    "val_a_aliases": item.get("val_a_aliases", []),
                    "val_b_aliases": item.get("val_b_aliases", []),
                    **metrics,
                }
                if item["sample_id"] in pc_map:
                    rec["p_conflict_prob"] = pc_map[item["sample_id"]]
                if item["sample_id"] in se_map:
                    rec["se_samples"] = se_map[item["sample_id"]]

                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")

            f_out.flush()
            del scores_cpu
            idx_cursor += len(batch)
            processed += len(batch)

            if args.save_hidden_states and hidden_cache and processed % 250 < len(batch):
                np.savez_compressed(npz_path, **hidden_cache)
            if processed % 50 < len(batch) or idx_cursor >= len(pending_with_len):
                print(f"[{processed}/{len(pending_with_len)}] elapsed={time.time() - t0:.1f}s")

    for h in hook_handles:
        h.remove()

    if args.save_hidden_states and hidden_cache:
        np.savez_compressed(npz_path, **hidden_cache)
        print(f"Saved {len(hidden_cache)} core hidden states -> {npz_path}")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Completed {processed} new samples -> {out_path}")


if __name__ == "__main__":
    main()
