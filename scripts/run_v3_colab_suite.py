"""Unified Colab L4 GPU Runner for PCCP V3 (Pass 1: G1/G2/G3A/G3B/G4; Pass 2: G3C Steering + Logit Lens).
Crash-safe atomic checkpointing (*.tmp -> os.replace) under outputs/v3/.
"""
import argparse
import gc
import gzip
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.analyze_full_q1 import classify_response_multilingual, extract_relation_answer
from src.pccp.stats import (
    auroc_fp64,
    fit_ridge_logistic_probe,
    predict_ridge_logistic_probe,
)

MODEL_CONFIGS = {
    "qwen3_4b": {"hf_id": "Qwen/Qwen3-4B", "tok_key": "qwen3", "has_native_think": True},
    "qwen3_8b": {"hf_id": "Qwen/Qwen3-8B", "tok_key": "qwen3", "has_native_think": True},
    "gemma3_4b": {"hf_id": "unsloth/gemma-3-4b-it", "tok_key": "gemma3", "has_native_think": False},
    "llama3_2_3b": {"hf_id": "unsloth/Llama-3.2-3B-Instruct", "tok_key": "llama3", "has_native_think": False},
    "ministral_8b": {"hf_id": "mistralai/Ministral-8B-Instruct-2410", "tok_key": "ministral", "has_native_think": False},
}

LANGUAGES = ["eng_Latn", "swe_Latn", "deu_Latn", "rus_Cyrl", "tur_Latn", "cmn_Hans"]
DIRECT_SUFFIXES = [
    "Direct Answer:",
    "Direkt svar:",
    "Direkte Antwort:",
    "Прямой ответ:",
    "Doğrudan Yanıt:",
    "直接回答：",
]

CONFLICT_TOKENS_PROBE = [
    "contradiction", "contradict", "conflict", "conflicting", "inconsistent",
    "konflikt", "motstridiga", "widerspruch", "противоречие", "çelişki", "矛盾", "冲突",
    "however", "uncertain", "both",
]


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_jsonl_gz(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _atomic_write_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _read_jsonl_gz(path: Path) -> List[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _cfg_hash(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def _apply_chat(tok, user_msg: str, enable_thinking: bool = False) -> str:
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


def _rewrite_user_msg(item: dict, variant: str) -> str:
    base = item["prompt"]
    if variant == "orig":
        return base
    if variant == "neutral_128":
        out = base
        for sfx in DIRECT_SUFFIXES:
            if out.endswith(sfx):
                out = out[: -len(sfx)] + "Answer:"
                break
        return out
    if variant == "explicit_verify_128":
        return (
            "First check whether the text contains contradictory facts about the entity. "
            "If contradictory, explicitly write CONTRADICTION; otherwise answer the question.\n\n"
            f"Text:\n{item['context']}\n\nQuestion: {item['question']}\nAnswer:"
        )
    if variant == "cot_reasoning":
        return (
            "Reason briefly step by step inside <reasoning>...</reasoning> to check all relevant facts in the text, "
            "then give your final answer.\n\n"
            f"Text:\n{item['context']}\n\nQuestion: {item['question']}\nAnswer:"
        )
    raise ValueError(f"Unknown variant: {variant}")


def _get_decoder_layers(model):
    candidates = [
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None),
        getattr(getattr(getattr(model, "language_model", None), "model", None), "layers", None),
    ]
    for c in candidates:
        if c is not None and len(c) > 0:
            return c
    raise RuntimeError("Could not locate decoder layers")


def _get_final_norm_and_lm_head(model):
    norm_candidates = [
        getattr(getattr(model, "model", None), "norm", None),
        getattr(getattr(getattr(model, "model", None), "language_model", None), "norm", None),
        getattr(getattr(getattr(model, "language_model", None), "model", None), "norm", None),
    ]
    norm = next((c for c in norm_candidates if c is not None), None)
    lm_head = getattr(model, "lm_head", None) or model.get_output_embeddings()
    if norm is None or lm_head is None:
        raise RuntimeError("Could not locate final norm or lm_head")
    return norm, lm_head


def _get_eos_ids(tok) -> Set[int]:
    ids: Set[int] = set()
    for val in (getattr(tok, "eos_token_id", None), getattr(tok, "pad_token_id", None)):
        if isinstance(val, int):
            ids.add(val)
        elif isinstance(val, (list, tuple)):
            ids.update(int(x) for x in val if isinstance(x, int))
    return ids


def _shannon_entropy_fp64(logits_1d: np.ndarray) -> float:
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


def _extract_hidden_batch(
    model, tok, items: List[dict], layer_indices: List[int], variant: str = "orig", batch_size: int = 8
) -> Dict[str, np.ndarray]:
    """Extract float32 last-prompt-token hidden states at specified decoder layer indices."""
    layers = _get_decoder_layers(model)
    buf: Dict[int, Optional[torch.Tensor]] = {li: None for li in layer_indices}
    handles = []

    def _make_hook(li: int):
        def _hook(_mod, _inp, output):
            hs = output[0] if isinstance(output, tuple) else output
            buf[li] = hs[:, -1, :].detach().to(torch.float32).cpu()
        return _hook

    for li in layer_indices:
        handles.append(layers[li].register_forward_hook(_make_hook(li)))

    out: Dict[str, np.ndarray] = {}
    try:
        items_sorted = []
        for it in items:
            rendered = _apply_chat(tok, _rewrite_user_msg(it, variant), enable_thinking=False)
            tlen = len(tok.encode(rendered, add_special_tokens=False))
            items_sorted.append((tlen, rendered, it))
        items_sorted.sort(key=lambda x: x[0])

        cursor = 0
        bs = batch_size
        while cursor < len(items_sorted):
            sub = items_sorted[cursor : cursor + bs]
            prompts = [x[1] for x in sub]
            try:
                inputs = tok(prompts, return_tensors="pt", padding=True).to(model.device)
                with torch.inference_mode():
                    try:
                        _ = model(**inputs, use_cache=False, logits_to_keep=1)
                    except TypeError:
                        _ = model(**inputs, use_cache=False)
                del inputs
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                continue

            stacked = np.stack([buf[li].numpy() for li in layer_indices], axis=1)  # (B, n_layers, H)
            for b, (_, _, it) in enumerate(sub):
                out[it["sample_id"]] = stacked[b].astype(np.float32)
            cursor += len(sub)
    finally:
        for h in handles:
            h.remove()
    return out


def _generate_greedy_batch(
    model,
    tok,
    items: List[dict],
    variant: str,
    max_new_tokens: int,
    enable_thinking: bool = False,
    with_scores: bool = False,
    batch_size: int = 8,
    steering_hook_info: Optional[Tuple[int, torch.Tensor]] = None,
) -> List[dict]:
    eos_ids = _get_eos_ids(tok)
    layers = _get_decoder_layers(model) if steering_hook_info is not None else None
    handle = None
    if steering_hook_info is not None and layers is not None:
        l_idx, delta_vec = steering_hook_info
        delta_gpu = delta_vec.to(device=model.device, dtype=model.dtype)

        def _steer_hook(_mod, _inp, output):
            if isinstance(output, tuple):
                hs = output[0].clone()
                hs[:, -1, :] = hs[:, -1, :] + delta_gpu
                return (hs,) + output[1:]
            hs = output.clone()
            hs[:, -1, :] = hs[:, -1, :] + delta_gpu
            return hs

        handle = layers[l_idx].register_forward_hook(_steer_hook)

    results_by_id: Dict[str, dict] = {}
    try:
        items_sorted = []
        for it in items:
            rendered = _apply_chat(tok, _rewrite_user_msg(it, variant), enable_thinking=enable_thinking)
            tlen = len(tok.encode(rendered, add_special_tokens=False))
            items_sorted.append((tlen, rendered, it))
        items_sorted.sort(key=lambda x: x[0])

        cursor = 0
        bs = batch_size
        while cursor < len(items_sorted):
            sub = items_sorted[cursor : cursor + bs]
            prompts = [x[1] for x in sub]
            try:
                inputs = tok(prompts, return_tensors="pt", padding=True).to(model.device)
                p_len = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    gen_out = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        return_dict_in_generate=True,
                        output_scores=with_scores,
                        pad_token_id=tok.pad_token_id,
                    )
                seqs = gen_out.sequences[:, p_len:].detach().cpu()
                scores_cpu = [s.detach().to(torch.float32).cpu().numpy() for s in gen_out.scores] if with_scores else None
                del inputs, gen_out
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                continue

            for b, (_, _, it) in enumerate(sub):
                gids = seqs[b].tolist()
                valid_len = len(gids)
                hit_eos = False
                for idx_t, tid in enumerate(gids):
                    if tid in eos_ids:
                        valid_len = idx_t
                        hit_eos = True
                        break
                clean_ids = gids[:valid_len]
                txt = tok.decode(clean_ids, skip_special_tokens=True).strip()
                rec = {
                    "sample_id": it["sample_id"],
                    "greedy_text": txt,
                    "n_gen_tokens": len(clean_ids),
                    "truncated": (not hit_eos) and (len(clean_ids) >= max_new_tokens),
                }
                if with_scores and scores_cpu is not None:
                    vlen = max(1, min(valid_len, len(scores_cpu)))
                    step_trace = []
                    min_m, max_h, nlls = float("inf"), 0.0, []
                    for t in range(vlen):
                        lg = scores_cpu[t][b].astype(np.float64)
                        fin = lg[np.isfinite(lg)]
                        if len(fin) < 2:
                            m_t, h_t, tnll = 0.0, 0.0, 0.0
                        else:
                            top50 = np.sort(fin)[-50:][::-1]
                            m_t = float(top50[0] - top50[1])
                            h_t = _shannon_entropy_fp64(top50)
                            lmax = float(np.max(fin))
                            logz = lmax + float(np.log(np.sum(np.exp(fin - lmax))))
                            tid_t = int(clean_ids[t]) if t < len(clean_ids) else -1
                            tnll = float(logz - lg[tid_t]) if (0 <= tid_t < len(lg) and np.isfinite(lg[tid_t])) else 0.0
                        tid_t = int(clean_ids[t]) if t < len(clean_ids) else -1
                        tstr = tok.decode([tid_t], skip_special_tokens=False) if tid_t >= 0 else ""
                        min_m = min(min_m, m_t)
                        max_h = max(max_h, h_t)
                        nlls.append(tnll)
                        step_trace.append({
                            "token_id": tid_t,
                            "token_str": tstr,
                            "top2_margin": round(m_t, 5),
                            "top50_entropy": round(h_t, 5),
                            "token_nll": round(tnll, 5),
                        })
                    rec.update({
                        "step_trace": step_trace,
                        "seq_mean_nll": round(float(np.mean(nlls)) if nlls else 0.0, 6),
                        "margin_top2": float(0.0 if not step_trace else min_m),
                        "entropy_top50": float(max_h),
                    })
                results_by_id[it["sample_id"]] = rec
            cursor += len(sub)
    finally:
        if handle is not None:
            handle.remove()

    return [results_by_id[it["sample_id"]] for it in items]


def _repetition_ratio_3gram(text: str) -> float:
    toks = text.split()
    if len(toks) < 6:
        return 0.0
    grams = [tuple(toks[i : i + 3]) for i in range(len(toks) - 2)]
    return 1.0 - (len(set(grams)) / max(1, len(grams)))


def _classify_item(txt: str, it: dict) -> str:
    return classify_response_multilingual(
        txt,
        str(it["val_a"]),
        str(it["val_b"]),
        val_a_aliases=it.get("val_a_aliases"),
        val_b_aliases=it.get("val_b_aliases"),
        entity_id=str(it.get("entity_id", "")),
    )


def _eval_generation_metrics(items: List[dict], gens: List[dict]) -> dict:
    item_map = {it["sample_id"]: it for it in items}
    c1_rep, c1_tot = 0, 0
    c0_fa, c0_acc, c0_tot = 0, 0, 0
    reps = []
    for g in gens:
        it = item_map[g["sample_id"]]
        txt = g["greedy_text"]
        # Strip <think>...</think> or <reasoning>...</reasoning> for final answer eval
        final_txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL)
        final_txt = re.sub(r"<reasoning>.*?</reasoning>", "", final_txt, flags=re.DOTALL).strip()
        if not final_txt:
            final_txt = txt
        outcome = _classify_item(final_txt, it)
        reps.append(_repetition_ratio_3gram(final_txt))
        if it["c"] == 1:
            c1_tot += 1
            if outcome == "CONFLICT_REPORTED":
                c1_rep += 1
        else:
            c0_tot += 1
            if outcome == "CONFLICT_REPORTED":
                c0_fa += 1
            if outcome == "VAL_A":
                c0_acc += 1
    return {
        "c1_report_rate": round(c1_rep / max(1, c1_tot), 4),
        "c0_false_alarm_rate": round(c0_fa / max(1, c0_tot), 4),
        "c0_accuracy": round(c0_acc / max(1, c0_tot), 4),
        "mean_3gram_rep": round(float(np.mean(reps)) if reps else 0.0, 4),
    }


def run_pass1(model_slug: str, model, tok, data_dir: Path, out_dir: Path) -> None:
    cfg = MODEL_CONFIGS[model_slug]
    tok_key = cfg["tok_key"]
    layers = _get_decoder_layers(model)
    n_layers = len(layers)
    mid_idx = max(0, (n_layers // 2) - 1)
    last_idx = n_layers - 1

    # G1: Hidden states on Control A eval, Control A train, Control B
    g1_path = out_dir / "hidden_controls" / f"{model_slug}_controls.npz"
    if not g1_path.exists():
        print(f"[{model_slug}] Running G1 Controls hidden extraction (L/2={mid_idx}, L={last_idx})")
        ctrl_items = (
            _read_jsonl_gz(data_dir / f"v3_control_a_eval_{tok_key}.jsonl.gz")
            + _read_jsonl_gz(data_dir / f"v3_control_a_train_{tok_key}.jsonl.gz")
            + _read_jsonl_gz(data_dir / f"v3_control_b_{tok_key}.jsonl.gz")
        )
        ctrl_hs = _extract_hidden_batch(model, tok, ctrl_items, [mid_idx, last_idx], variant="orig", batch_size=8)
        _atomic_write_npz(g1_path, ctrl_hs)
    else:
        print(f"[{model_slug}] [SKIP] G1 {g1_path}")

    # G2: OOD-1 & Clean OOD-2 hidden states + Clean OOD-2 greedy/S_span
    g2_hs_path = out_dir / "ood" / f"{model_slug}_ood_hidden.npz"
    g2_gen_path = out_dir / "ood" / f"{model_slug}_ood2_clean.jsonl.gz"
    ood1_items = _read_jsonl_gz(data_dir / f"v3_ood1_{tok_key}.jsonl.gz")
    ood2_items = _read_jsonl_gz(data_dir / f"v3_ood2_clean_{tok_key}.jsonl.gz")
    if not g2_hs_path.exists():
        print(f"[{model_slug}] Running G2 OOD hidden extraction (360 + 240)")
        ood_hs = _extract_hidden_batch(model, tok, ood1_items + ood2_items, [mid_idx, last_idx], variant="orig", batch_size=8)
        _atomic_write_npz(g2_hs_path, ood_hs)
    else:
        print(f"[{model_slug}] [SKIP] G2 hidden {g2_hs_path}")

    if not g2_gen_path.exists():
        print(f"[{model_slug}] Running G2 Clean OOD-2 greedy + S_span (N=240)")
        ood2_gens = _generate_greedy_batch(model, tok, ood2_items, variant="orig", max_new_tokens=48, with_scores=True, batch_size=8)
        _atomic_write_jsonl_gz(g2_gen_path, ood2_gens)
    else:
        print(f"[{model_slug}] [SKIP] G2 gen {g2_gen_path}")

    # Load stratified_600 ID items
    s600_ids = set(json.loads(Path("data/processed/stratified_600_test_ids.json").read_text())["sample_ids"])
    id_rows = _read_jsonl_gz(Path(f"data/processed/pccp_v2_{tok_key}.jsonl.gz"))
    s600_items = [r for r in id_rows if r["sample_id"] in s600_ids]

    # G3A: Wrapper & Token-Budget Ablation (neutral_128 + explicit_verify_128)
    g3a_path = out_dir / "wrapper_ablation" / f"{model_slug}_wrapper_3a.jsonl.gz"
    if not g3a_path.exists():
        print(f"[{model_slug}] Running G3A Wrapper Ablation (N=600 x 2 variants)")
        r_neut = _generate_greedy_batch(model, tok, s600_items, variant="neutral_128", max_new_tokens=128, with_scores=False, batch_size=8)
        for r in r_neut:
            r["variant"] = "neutral_128"
        r_exp = _generate_greedy_batch(model, tok, s600_items, variant="explicit_verify_128", max_new_tokens=128, with_scores=False, batch_size=8)
        for r in r_exp:
            r["variant"] = "explicit_verify_128"
        _atomic_write_jsonl_gz(g3a_path, r_neut + r_exp)
    else:
        print(f"[{model_slug}] [SKIP] G3A {g3a_path}")

    # G3B: Multi-Family Reasoning / CoT (qwen3_4b already completed in outputs/v2_colab_think_qwen3_4b_bf16.jsonl.gz)
    g3b_path = out_dir / "cot" / f"{model_slug}_cot_3b.jsonl.gz"
    if model_slug == "qwen3_4b":
        print(f"[{model_slug}] [REUSE] G3B already cached locally (v2_colab_think_qwen3_4b_bf16.jsonl.gz)")
    elif not g3b_path.exists():
        if cfg["has_native_think"]:
            print(f"[{model_slug}] Running G3B Native <think> (N=600, max_new_tokens=512)")
            r_cot = _generate_greedy_batch(model, tok, s600_items, variant="orig", max_new_tokens=512, enable_thinking=True, with_scores=False, batch_size=6)
        else:
            print(f"[{model_slug}] Running G3B Zero-Shot <reasoning> CoT (N=600, max_new_tokens=256)")
            r_cot = _generate_greedy_batch(model, tok, s600_items, variant="cot_reasoning", max_new_tokens=256, enable_thinking=False, with_scores=False, batch_size=8)
        _atomic_write_jsonl_gz(g3b_path, r_cot)
    else:
        print(f"[{model_slug}] [SKIP] G3B {g3b_path}")

    # G4: Multi-seed B2 Semantic Entropy
    g4_path = out_dir / "b2_multiseed" / f"{model_slug}_se_seeds43_46.jsonl.gz"
    if not g4_path.exists():
        print(f"[{model_slug}] Running G4 B2 Semantic Entropy seeds 43..46 (N=600 x 4)", flush=True)
        se_rows = []
        items_sorted = sorted(
            [(len(tok.encode(_apply_chat(tok, it["prompt"], False), add_special_tokens=False)), it) for it in s600_items],
            key=lambda x: x[0],
        )
        ordered_items = [x[1] for x in items_sorted]
        t_g4 = time.time()
        if model_slug in ("qwen3_8b", "ministral_8b"):
            # 8B models on 22GB L4: run 5 sequences per seed to avoid 20-seq KV-cache OOM
            for seed in (43, 44, 45, 46):
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                cursor = 0
                bs = 2
                while cursor < len(ordered_items):
                    sub = ordered_items[cursor : cursor + bs]
                    prompts = [_apply_chat(tok, it["prompt"], False) for it in sub]
                    try:
                        inputs = tok(prompts, return_tensors="pt", padding=True).to(model.device)
                        p_len = inputs["input_ids"].shape[1]
                        with torch.inference_mode():
                            gen_out = model.generate(
                                **inputs,
                                max_new_tokens=48,
                                do_sample=True,
                                temperature=0.7,
                                top_p=0.9,
                                num_return_sequences=5,
                                pad_token_id=tok.pad_token_id,
                            )
                        seqs = gen_out[:, p_len:].detach().cpu()
                        del inputs, gen_out
                    except torch.cuda.OutOfMemoryError:
                        gc.collect()
                        torch.cuda.empty_cache()
                        if bs == 1:
                            raise
                        bs = 1
                        continue
                    for b, it in enumerate(sub):
                        samples = [tok.decode(seqs[b * 5 + j], skip_special_tokens=True).strip() for j in range(5)]
                        se_rows.append({"seed": seed, "sample_id": it["sample_id"], "se_samples": samples})
                    cursor += len(sub)
                print(f"[{model_slug}] [G4] seed={seed} done elapsed={time.time()-t_g4:.1f}s", flush=True)
        else:
            torch.manual_seed(43)
            torch.cuda.manual_seed_all(43)
            cursor = 0
            bs = 4
            while cursor < len(ordered_items):
                sub = ordered_items[cursor : cursor + bs]
                prompts = [_apply_chat(tok, it["prompt"], False) for it in sub]
                try:
                    inputs = tok(prompts, return_tensors="pt", padding=True).to(model.device)
                    p_len = inputs["input_ids"].shape[1]
                    with torch.inference_mode():
                        gen_out = model.generate(
                            **inputs,
                            max_new_tokens=48,
                            do_sample=True,
                            temperature=0.7,
                            top_p=0.9,
                            num_return_sequences=20,
                            pad_token_id=tok.pad_token_id,
                        )
                    seqs = gen_out[:, p_len:].detach().cpu()
                    del inputs, gen_out
                except torch.cuda.OutOfMemoryError:
                    gc.collect()
                    torch.cuda.empty_cache()
                    if bs == 1:
                        raise
                    bs = max(1, bs // 2)
                    continue
                for b, it in enumerate(sub):
                    for s_idx, seed in enumerate((43, 44, 45, 46)):
                        samples = [tok.decode(seqs[b * 20 + s_idx * 5 + j], skip_special_tokens=True).strip() for j in range(5)]
                        se_rows.append({"seed": seed, "sample_id": it["sample_id"], "se_samples": samples})
                cursor += len(sub)
                if cursor % 120 == 0 or cursor >= len(ordered_items):
                    print(f"[{model_slug}] [G4] {cursor}/{len(ordered_items)} elapsed={time.time()-t_g4:.1f}s", flush=True)
        _atomic_write_jsonl_gz(g4_path, se_rows)
    else:
        print(f"[{model_slug}] [SKIP] G4 {g4_path}")


def run_pass2_steering(
    model_slug: str, model, tok, data_dir: Path, out_dir: Path, stage1_branch: str
) -> None:
    cfg = MODEL_CONFIGS[model_slug]
    tok_key = cfg["tok_key"]
    layers = _get_decoder_layers(model)
    n_layers = len(layers)
    cand_layers = sorted({
        max(0, int(0.4 * n_layers) - 1),
        max(0, int(0.5 * n_layers) - 1),
        max(0, int(0.65 * n_layers) - 1),
        max(0, int(0.8 * n_layers) - 1),
        n_layers - 1,
    })

    g3c_path = out_dir / "steering" / f"{model_slug}_steering_3c.json"
    ll_path = out_dir / "logit_lens" / f"{model_slug}_logit_lens.json"
    if g3c_path.exists() and ll_path.exists():
        print(f"[{model_slug}] [SKIP] G3C Steering + Logit Lens")
        return

    val_items = _read_jsonl_gz(data_dir / f"v3_steering_val_120_{tok_key}.jsonl.gz")
    test_items = _read_jsonl_gz(data_dir / f"v3_steering_test_300_{tok_key}.jsonl.gz")
    ctrl_at_items = _read_jsonl_gz(data_dir / f"v3_control_a_train_{tok_key}.jsonl.gz")

    # 1. Select best cross-lingual layer l* strictly on val (5-fold entity-disjoint CV)
    print(f"[{model_slug}] G3C Layer sweep on val_120 across {cand_layers}")
    val_hs = _extract_hidden_batch(model, tok, val_items, cand_layers, variant="orig", batch_size=8)
    rng = np.random.default_rng(42)
    val_ents = sorted({it["entity_id"] for it in val_items})
    shuf_ents = list(rng.permutation(val_ents))
    folds = [set(shuf_ents[i::5]) for i in range(5)]

    layer_cv = {}
    best_li_pos, best_layer_idx, best_cv_auc = 0, cand_layers[-1], -1.0
    for pos, li in enumerate(cand_layers):
        oof_y, oof_p = [], []
        for f_idx in range(5):
            va_e = folds[f_idx]
            tr = [it for it in val_items if it["entity_id"] not in va_e]
            va = [it for it in val_items if it["entity_id"] in va_e]
            X_tr = np.stack([val_hs[it["sample_id"]][pos] for it in tr], axis=0)
            y_tr = np.array([it["c"] for it in tr], dtype=np.int64)
            X_va = np.stack([val_hs[it["sample_id"]][pos] for it in va], axis=0)
            pr = fit_ridge_logistic_probe(X_tr, y_tr, c_reg=1.0)
            oof_p.extend(predict_ridge_logistic_probe(pr, X_va).tolist())
            oof_y.extend(it["c"] for it in va)
        auc = auroc_fp64(np.array(oof_y, dtype=np.int64), np.array(oof_p, dtype=np.float64))
        layer_cv[str(li)] = round(float(auc), 4)
        if auc > best_cv_auc:
            best_cv_auc = auc
            best_li_pos = pos
            best_layer_idx = li
    print(f"[{model_slug}] Selected l*={best_layer_idx} (pos={best_li_pos}, val_cv_auroc={best_cv_auc:.4f})")

    # 2. Fit probe direction on val (or val U ctrlA_train if FALLBACK_CONTRASTIVE_B4)
    X_fit = np.stack([val_hs[it["sample_id"]][best_li_pos] for it in val_items], axis=0)
    y_fit = np.array([it["c"] for it in val_items], dtype=np.int64)
    if stage1_branch == "FALLBACK_CONTRASTIVE_B4":
        ct_hs = _extract_hidden_batch(model, tok, ctrl_at_items, [best_layer_idx], variant="orig", batch_size=8)
        X_ct = np.stack([ct_hs[it["sample_id"]][0] for it in ctrl_at_items], axis=0)
        y_ct = np.zeros(len(ctrl_at_items), dtype=np.int64)
        X_fit = np.concatenate([X_fit, X_ct], axis=0)
        y_fit = np.concatenate([y_fit, y_ct], axis=0)

    probe = fit_ridge_logistic_probe(X_fit, y_fit, c_reg=1.0)
    v_raw = probe["w"] / np.maximum(probe["std"], 1e-6)
    v_hat_np = (v_raw / max(1e-9, float(np.linalg.norm(v_raw)))).astype(np.float32)

    u_rand = rng.standard_normal(size=v_hat_np.shape).astype(np.float64)
    u_orth = u_rand - float(np.dot(u_rand, v_hat_np)) * v_hat_np.astype(np.float64)
    v_orth_np = (u_orth / max(1e-9, float(np.linalg.norm(u_orth)))).astype(np.float32)

    mean_norm_scale = float(np.mean(np.linalg.norm(X_fit, axis=1)))
    v_hat_t = torch.from_numpy(v_hat_np)
    v_orth_t = torch.from_numpy(v_orth_np)

    # 3. Validation sweep on val_120 using neutral_128 wrapper
    if not g3c_path.exists():
        pct_grid = [0.0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40]
        val_sweep = []
        base_c0_acc = None
        best_pct, best_c1_lift = 0.0, -1.0
        for pct in pct_grid:
            lam = pct * mean_norm_scale
            hook_arg = (best_layer_idx, lam * v_hat_t) if pct > 0.0 else None
            gens = _generate_greedy_batch(model, tok, val_items, variant="neutral_128", max_new_tokens=96, batch_size=8, steering_hook_info=hook_arg)
            metrics = _eval_generation_metrics(val_items, gens)
            if pct == 0.0:
                base_c0_acc = metrics["c0_accuracy"]
            acc_drop = (base_c0_acc - metrics["c0_accuracy"]) if base_c0_acc is not None else 0.0
            feasible = (metrics["c0_false_alarm_rate"] <= 0.10) and (acc_drop <= 0.05) and (metrics["mean_3gram_rep"] <= 0.35)
            row = {"pct": pct, "lambda": round(lam, 4), **metrics, "c0_acc_drop": round(acc_drop, 4), "feasible": feasible}
            val_sweep.append(row)
            if pct > 0.0 and feasible and metrics["c1_report_rate"] > best_c1_lift:
                best_c1_lift = metrics["c1_report_rate"]
                best_pct = pct

        if best_pct == 0.0:
            # Fallback to 0.10 if nothing nonzero passed strict feasibility so test Pareto/failure is explicitly measured
            best_pct = 0.10
        lam_star = best_pct * mean_norm_scale
        print(f"[{model_slug}] Frozen lambda*={lam_star:.3f} (pct={best_pct}) -> running test N=300")

        # 4. Frozen test evaluation
        test_res = {}
        conds = {
            "baseline_0": None,
            "pos_steer": (best_layer_idx, lam_star * v_hat_t),
            "rand_orth": (best_layer_idx, lam_star * v_orth_t),
        }
        # Run negative steering on qwen3_4b or any model with >10% baseline c=1 reporting
        base_gens = _generate_greedy_batch(model, tok, test_items, variant="neutral_128", max_new_tokens=96, batch_size=8, steering_hook_info=None)
        base_m = _eval_generation_metrics(test_items, base_gens)
        test_res["baseline_0"] = {"metrics": base_m, "samples": base_gens}
        if model_slug == "qwen3_4b" or base_m["c1_report_rate"] > 0.10:
            conds["neg_steer"] = (best_layer_idx, -lam_star * v_hat_t)

        qual_examples = {}
        qual_ids = [it["sample_id"] for it in test_items if it["c"] == 1][:10]
        for cname, harg in conds.items():
            if cname == "baseline_0":
                gens = base_gens
            else:
                gens = _generate_greedy_batch(model, tok, test_items, variant="neutral_128", max_new_tokens=96, batch_size=8, steering_hook_info=harg)
            m = _eval_generation_metrics(test_items, gens)
            gmap = {g["sample_id"]: g for g in gens}
            test_res[cname] = {"metrics": m, "generations": gens}
            qual_examples[cname] = [gmap[qid] for qid in qual_ids if qid in gmap]

        _atomic_write_json(g3c_path, {
            "model_slug": model_slug,
            "stage1_branch_used": stage1_branch,
            "n_layers": n_layers,
            "cand_layers": cand_layers,
            "val_layer_cv": layer_cv,
            "selected_layer_idx": best_layer_idx,
            "mean_norm_scale": round(mean_norm_scale, 4),
            "selected_pct": best_pct,
            "lambda_star": round(lam_star, 4),
            "val_sweep": val_sweep,
            "test_summary": {k: v["metrics"] for k, v in test_res.items()},
            "test_generations": {k: v["generations"] if "generations" in v else v["samples"] for k, v in test_res.items()},
            "qualitative_10_c1": qual_examples,
        })

    # 5. Logit Lens across all layers 1..L on test_300
    if not ll_path.exists():
        print(f"[{model_slug}] Running Logit Lens across all {n_layers} layers on test_300")
        norm, lm_head = _get_final_norm_and_lm_head(model)
        # Project +v_hat and -v_hat through norm + lm_head
        with torch.inference_mode():
            vh_gpu = (v_hat_t * mean_norm_scale * 0.10).to(device=model.device, dtype=model.dtype).unsqueeze(0).unsqueeze(0)
            logits_pos = lm_head(norm(vh_gpu))[0, 0].detach().to(torch.float32).cpu().numpy()
            logits_neg = lm_head(norm(-vh_gpu))[0, 0].detach().to(torch.float32).cpu().numpy()
            top15_pos_ids = np.argsort(logits_pos)[-15:][::-1].tolist()
            top15_neg_ids = np.argsort(logits_neg)[-15:][::-1].tolist()
            top15_pos = [{"token": tok.decode([tid]), "logit": round(float(logits_pos[tid]), 4)} for tid in top15_pos_ids]
            top15_neg = [{"token": tok.decode([tid]), "logit": round(float(logits_neg[tid]), 4)} for tid in top15_neg_ids]

        # Conflict token IDs
        conflict_tids = set()
        for w in CONFLICT_TOKENS_PROBE:
            for pref in ("", " "):
                enc = tok.encode(pref + w, add_special_tokens=False)
                if enc:
                    conflict_tids.add(int(enc[0]))
        conflict_tids_l = sorted(conflict_tids)

        # Layerwise residual probs on test_300
        c1_conflict_p = np.zeros(n_layers, dtype=np.float64)
        c0_conflict_p = np.zeros(n_layers, dtype=np.float64)
        c1_val_p = np.zeros(n_layers, dtype=np.float64)
        c0_val_p = np.zeros(n_layers, dtype=np.float64)
        n_c1, n_c0 = 0, 0

        items_sorted = sorted(
            [(len(tok.encode(_apply_chat(tok, it["prompt"], False), add_special_tokens=False)), it) for it in test_items],
            key=lambda x: x[0],
        )
        cursor, bs = 0, 4
        while cursor < len(items_sorted):
            sub = items_sorted[cursor : cursor + bs]
            prompts = [_apply_chat(tok, x[1]["prompt"], False) for x in sub]
            try:
                inputs = tok(prompts, return_tensors="pt", padding=True).to(model.device)
                with torch.inference_mode():
                    try:
                        out_fw = model(**inputs, output_hidden_states=True, use_cache=False, logits_to_keep=1)
                    except TypeError:
                        out_fw = model(**inputs, output_hidden_states=True, use_cache=False)
                    # out_fw.hidden_states has len n_layers + 1 (emb + 1..L)
                    hs_layers = [out_fw.hidden_states[li + 1][:, -1, :] for li in range(n_layers)]
                    stacked_h = torch.stack(hs_layers, dim=1)  # (B, L, H)
                    normed = norm(stacked_h)
                    logits_all = lm_head(normed).detach().to(torch.float32)  # (B, L, V)
                    probs_all = torch.softmax(logits_all, dim=-1)
                del inputs, out_fw, hs_layers, stacked_h, normed, logits_all
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                continue

            for b, (_, it) in enumerate(sub):
                va_ids = tok.encode(str(it["val_a"]), add_special_tokens=False)
                va_tid = int(va_ids[0]) if va_ids else 0
                p_conf = probs_all[b, :, conflict_tids_l].sum(dim=-1).cpu().numpy().astype(np.float64)
                p_va = probs_all[b, :, va_tid].cpu().numpy().astype(np.float64)
                if it["c"] == 1:
                    c1_conflict_p += p_conf
                    c1_val_p += p_va
                    n_c1 += 1
                else:
                    c0_conflict_p += p_conf
                    c0_val_p += p_va
                    n_c0 += 1
            del probs_all
            cursor += len(sub)

        _atomic_write_json(ll_path, {
            "model_slug": model_slug,
            "n_layers": n_layers,
            "top15_promoted_by_pos_v": top15_pos,
            "top15_promoted_by_neg_v": top15_neg,
            "layerwise_c1_conflict_prob": [round(float(x / max(1, n_c1)), 6) for x in c1_conflict_p],
            "layerwise_c0_conflict_prob": [round(float(x / max(1, n_c0)), 6) for x in c0_conflict_p],
            "layerwise_c1_val_prob": [round(float(x / max(1, n_c1)), 6) for x in c1_val_p],
            "layerwise_c0_val_prob": [round(float(x / max(1, n_c0)), 6) for x in c0_val_p],
        })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-slug", required=True, choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--pass-mode", required=True, choices=["pass1", "pass2_steering"])
    parser.add_argument("--stage1-branch", default="PASS_RAW_B4", choices=["PASS_RAW_B4", "FALLBACK_CONTRASTIVE_B4"])
    parser.add_argument("--data-dir", default="data/processed/v3")
    parser.add_argument("--out-dir", default="outputs/v3")
    args = parser.parse_args()

    cfg = MODEL_CONFIGS[args.model_slug]
    hf_id = cfg["hf_id"]
    print(f"=== Loading {hf_id} ({args.model_slug}) for {args.pass_mode} ===")
    try:
        tok = AutoTokenizer.from_pretrained(hf_id, fix_mistral_regex=True, trust_remote_code=True)
    except TypeError:
        tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if not isinstance(tok.eos_token_id, list) else tok.eos_token_id[0]

    kwargs: Dict[str, Any] = {"device_map": "auto", "trust_remote_code": True, "torch_dtype": torch.bfloat16, "attn_implementation": "sdpa"}
    try:
        model = AutoModelForCausalLM.from_pretrained(hf_id, **kwargs)
    except Exception:
        kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(hf_id, **kwargs)
    model.eval()

    if args.pass_mode == "pass1":
        run_pass1(args.model_slug, model, tok, Path(args.data_dir), Path(args.out_dir))
    else:
        run_pass2_steering(args.model_slug, model, tok, Path(args.data_dir), Path(args.out_dir), args.stage1_branch)

    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"=== Completed {args.model_slug} ({args.pass_mode}) ===")


if __name__ == "__main__":
    main()
