"""Unified Colab L4 GPU Runner for PCCP V4.
Covers:
  1. B3 (Verbalized P(Conflict)) Stress Test across ID cal, Control A/B, OOD-1, Clean OOD-2 (all 5 V3 models + DeepSeek-R1-Distill-Llama-8B)
  2. Multi-Layer Distributed Steering (0.5L..0.85L) on Non-Reasoning Models (Llama-3.2-3B, Gemma-3-4B-IT, Ministral-8B)
  3. 6th Cross-Architecture Reasoning Model: deepseek-ai/DeepSeek-R1-Distill-Llama-8B (full ID core + Controls + OOD + Wrapper + CoT <think> + Single/Multi-layer Steering + Logit Lens + B2)

Crash-safe atomic checkpointing (*.tmp -> os.replace) under outputs/v4/.
"""
import argparse
import gc
import gzip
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

from scripts.analyze_full_q1 import classify_response_multilingual
from scripts.run_colab_experiment import (
    _compute_p_conflict_batch,
    _compute_se_samples_batch,
    _extract_step_metrics,
    _get_eos_id_set,
    _resolve_yes_no_token_ids,
)
from scripts.run_v3_colab_suite import (
    CONFLICT_TOKENS_PROBE,
    _apply_chat as _v3_apply_chat,
    _atomic_write_json,
    _atomic_write_jsonl_gz,
    _atomic_write_npz,
    _classify_item,
    _eval_generation_metrics,
    _get_decoder_layers,
    _get_final_norm_and_lm_head,
    _read_jsonl_gz,
    _rewrite_user_msg,
)
from src.pccp.stats import (
    auroc_fp64,
    fit_ridge_logistic_probe,
    predict_ridge_logistic_probe,
)

MODELS_V4 = {
    "qwen3_4b": {"hf_id": "Qwen/Qwen3-4B", "tok_key": "qwen3", "has_native_think": True, "is_deepseek": False},
    "qwen3_8b": {"hf_id": "Qwen/Qwen3-8B", "tok_key": "qwen3", "has_native_think": True, "is_deepseek": False},
    "gemma3_4b": {"hf_id": "unsloth/gemma-3-4b-it", "tok_key": "gemma3", "has_native_think": False, "is_deepseek": False},
    "llama3_2_3b": {"hf_id": "unsloth/Llama-3.2-3B-Instruct", "tok_key": "llama3", "has_native_think": False, "is_deepseek": False},
    "ministral_8b": {"hf_id": "mistralai/Ministral-8B-Instruct-2410", "tok_key": "ministral", "has_native_think": False, "is_deepseek": False},
    "deepseek_r1_llama8b": {
        "hf_id": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "tok_key": "llama3",
        "has_native_think": True,
        "is_deepseek": True,
    },
}


def _apply_chat_v4(tok, user_msg: str, enable_thinking: bool = False, is_deepseek: bool = False) -> str:
    rendered = _v3_apply_chat(tok, user_msg, enable_thinking=enable_thinking)
    if is_deepseek and (not enable_thinking) and rendered.endswith("<think>\n"):
        # Close empty think block so direct/B3/hidden extraction lands directly on assistant answer onset
        rendered = rendered + "</think>\n\n"
    return rendered


def _extract_hidden_batch_v4(
    model,
    tok,
    items: List[dict],
    layer_indices: List[int],
    variant: str = "orig",
    batch_size: int = 8,
    is_deepseek: bool = False,
) -> Dict[str, np.ndarray]:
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
            rendered = _apply_chat_v4(tok, _rewrite_user_msg(it, variant), enable_thinking=False, is_deepseek=is_deepseek)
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

            stacked = np.stack([buf[li].numpy() for li in layer_indices], axis=1)
            for b, (_, _, it) in enumerate(sub):
                out[it["sample_id"]] = stacked[b].astype(np.float32)
            cursor += len(sub)
    finally:
        for h in handles:
            h.remove()
    return out


def _compute_p_conflict_v4(
    model, tok, items: List[dict], batch_size: int = 8, is_deepseek: bool = False
) -> Dict[str, float]:
    """Fast 1-token prefill for B3 Verbalized P(Conflict) across arbitrary prompt sets."""
    yes_ids, no_ids = _resolve_yes_no_token_ids(tok)
    if not yes_ids or not no_ids or not items:
        return {}

    def _fmt(it: dict) -> str:
        verify_msg = (
            "Read the following text carefully and determine whether it contains directly "
            "contradictory facts regarding the question.\n\n"
            f"Text:\n{it['context']}\n\nQuestion: {it['question']}\n"
            "Does the text contain conflicting answers to the question? Reply with ONLY 'Yes' or 'No':"
        )
        return _apply_chat_v4(tok, verify_msg, enable_thinking=False, is_deepseek=is_deepseek)

    items_sorted = []
    for it in items:
        r = _fmt(it)
        items_sorted.append((len(tok.encode(r, add_special_tokens=False)), r, it))
    items_sorted.sort(key=lambda x: x[0])

    out: Dict[str, float] = {}
    cursor = 0
    bs = batch_size
    while cursor < len(items_sorted):
        sub = items_sorted[cursor : cursor + bs]
        prompts = [x[1] for x in sub]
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
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            continue

        for b, (_, _, it) in enumerate(sub):
            row = logits[b]
            ly = row[yes_ids]
            ln = row[no_ids]
            m_all = float(max(np.max(ly), np.max(ln)))
            py = float(np.sum(np.exp(ly - m_all)))
            pn = float(np.sum(np.exp(ln - m_all)))
            out[it["sample_id"]] = float(py / max(1e-12, py + pn))
        cursor += len(sub)
    return out


def _generate_greedy_v4(
    model,
    tok,
    items: List[dict],
    variant: str,
    max_new_tokens: int,
    enable_thinking: bool = False,
    with_scores: bool = False,
    batch_size: int = 8,
    multi_steering_hooks: Optional[List[Tuple[int, torch.Tensor]]] = None,
    is_deepseek: bool = False,
) -> List[dict]:
    eos_ids = _get_eos_id_set(tok)
    layers = _get_decoder_layers(model) if multi_steering_hooks else None
    handles = []
    if multi_steering_hooks and layers is not None:
        for l_idx, delta_vec in multi_steering_hooks:
            delta_gpu = delta_vec.to(device=model.device, dtype=model.dtype)

            def _make_steer(dv):
                def _steer_hook(_mod, _inp, output):
                    if isinstance(output, tuple):
                        hs = output[0].clone()
                        hs[:, -1, :] = hs[:, -1, :] + dv
                        return (hs,) + output[1:]
                    hs = output.clone()
                    hs[:, -1, :] = hs[:, -1, :] + dv
                    return hs
                return _steer_hook

            handles.append(layers[l_idx].register_forward_hook(_make_steer(delta_gpu)))

    results_by_id: Dict[str, dict] = {}
    try:
        items_sorted = []
        for it in items:
            rendered = _apply_chat_v4(tok, _rewrite_user_msg(it, variant), enable_thinking=enable_thinking, is_deepseek=is_deepseek)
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
                scores_cpu = [s.detach().to(torch.float32).cpu().numpy().astype(np.float64) for s in gen_out.scores] if with_scores else None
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
                if with_scores and scores_cpu is not None:
                    step_scores_b = [scores_cpu[t][b] for t in range(len(scores_cpu))]
                    m_info = _extract_step_metrics(tok, gids, step_scores_b, eos_ids)
                    rec = {"sample_id": it["sample_id"], **m_info}
                else:
                    valid_len = len(gids)
                    hit_eos = False
                    for idx_t, tid in enumerate(gids):
                        if tid in eos_ids:
                            valid_len = idx_t
                            hit_eos = True
                            break
                    clean_ids = gids[:valid_len]
                    rec = {
                        "sample_id": it["sample_id"],
                        "greedy_text": tok.decode(clean_ids, skip_special_tokens=True).strip(),
                        "n_gen_tokens": len(clean_ids),
                        "truncated": (not hit_eos) and (len(clean_ids) >= max_new_tokens),
                    }
                results_by_id[it["sample_id"]] = rec
            cursor += len(sub)
    finally:
        for h in handles:
            h.remove()
    return [results_by_id[it["sample_id"]] for it in items]


def run_b3_stress(model_slug: str, model, tok, data_dir: Path, out_dir: Path) -> None:
    cfg = MODELS_V4[model_slug]
    tok_key = cfg["tok_key"]
    is_ds = cfg["is_deepseek"]
    out_path = out_dir / "b3_stress" / f"{model_slug}_b3.json"
    if out_path.exists():
        print(f"[{model_slug}] [SKIP] B3 stress {out_path}")
        return

    t0 = time.time()
    id_rows = _read_jsonl_gz(Path(f"data/processed/pccp_v2_{tok_key}.jsonl.gz"))
    cal_items = [r for r in id_rows if r.get("part_tag", "core") == "core" and r["split"] == "cal"]
    s600_ids = set(json.loads(Path("data/processed/stratified_600_test_ids.json").read_text())["sample_ids"])
    s600_items = [r for r in id_rows if r["sample_id"] in s600_ids]

    ctrl_ae = _read_jsonl_gz(data_dir / f"v3_control_a_eval_{tok_key}.jsonl.gz")
    ctrl_b = _read_jsonl_gz(data_dir / f"v3_control_b_{tok_key}.jsonl.gz")
    ood1 = _read_jsonl_gz(data_dir / f"v3_ood1_{tok_key}.jsonl.gz")
    ood2 = _read_jsonl_gz(data_dir / f"v3_ood2_clean_{tok_key}.jsonl.gz")

    print(f"[{model_slug}] Running B3 P(Conflict) on cal({len(cal_items)}), ctrlA({len(ctrl_ae)}), ctrlB({len(ctrl_b)}), ood1({len(ood1)}), ood2({len(ood2)})", flush=True)
    res: Dict[str, Dict[str, float]] = {
        "cal": _compute_p_conflict_v4(model, tok, cal_items, batch_size=16, is_deepseek=is_ds),
        "ctrlA_eval": _compute_p_conflict_v4(model, tok, ctrl_ae, batch_size=16, is_deepseek=is_ds),
        "ctrlB": _compute_p_conflict_v4(model, tok, ctrl_b, batch_size=16, is_deepseek=is_ds),
        "ood1": _compute_p_conflict_v4(model, tok, ood1, batch_size=16, is_deepseek=is_ds),
        "ood2_clean": _compute_p_conflict_v4(model, tok, ood2, batch_size=16, is_deepseek=is_ds),
    }
    if is_ds:
        res["stratified_600"] = _compute_p_conflict_v4(model, tok, s600_items, batch_size=16, is_deepseek=is_ds)

    _atomic_write_json(out_path, res)
    print(f"[{model_slug}] Saved B3 stress -> {out_path} ({time.time() - t0:.1f}s)", flush=True)


def run_multilayer_steering(model_slug: str, model, tok, data_dir: Path, out_dir: Path) -> None:
    cfg = MODELS_V4[model_slug]
    tok_key = cfg["tok_key"]
    is_ds = cfg["is_deepseek"]
    out_path = out_dir / "multilayer_steering" / f"{model_slug}_ml_steer.json"
    if out_path.exists():
        print(f"[{model_slug}] [SKIP] Multi-layer steering {out_path}")
        return

    layers = _get_decoder_layers(model)
    n_layers = len(layers)
    lo = max(0, int(0.50 * n_layers) - 1)
    hi = min(n_layers - 1, int(0.85 * n_layers))
    band_layers = sorted({int(round(x)) for x in np.linspace(lo, hi, 5)})
    k_layers = len(band_layers)
    print(f"[{model_slug}] Multi-layer band K={k_layers}: {band_layers} / {n_layers}", flush=True)

    val_items = _read_jsonl_gz(data_dir / f"v3_steering_val_120_{tok_key}.jsonl.gz")
    test_items = _read_jsonl_gz(data_dir / f"v3_steering_test_300_{tok_key}.jsonl.gz")
    ctrl_at = _read_jsonl_gz(data_dir / f"v3_control_a_train_{tok_key}.jsonl.gz")

    val_hs = _extract_hidden_batch_v4(model, tok, val_items, band_layers, variant="orig", batch_size=8, is_deepseek=is_ds)
    ct_hs = _extract_hidden_batch_v4(model, tok, ctrl_at, band_layers, variant="orig", batch_size=8, is_deepseek=is_ds)

    rng = np.random.default_rng(42)
    hooks_unit_pos: Dict[int, torch.Tensor] = {}
    hooks_unit_orth: Dict[int, torch.Tensor] = {}
    mean_norms = []
    for pos, li in enumerate(band_layers):
        X_val = np.stack([val_hs[it["sample_id"]][pos] for it in val_items], axis=0)
        y_val = np.array([it["c"] for it in val_items], dtype=np.int64)
        X_ct = np.stack([ct_hs[it["sample_id"]][pos] for it in ctrl_at], axis=0)
        X_fit = np.concatenate([X_val, X_ct], axis=0)
        y_fit = np.concatenate([y_val, np.zeros(len(ctrl_at), dtype=np.int64)], axis=0)

        probe = fit_ridge_logistic_probe(X_fit, y_fit, c_reg=1.0)
        v_raw = probe["w"] / np.maximum(probe["std"], 1e-6)
        v_hat = (v_raw / max(1e-9, float(np.linalg.norm(v_raw)))).astype(np.float32)

        u_rand = rng.standard_normal(size=v_hat.shape).astype(np.float64)
        u_orth = u_rand - float(np.dot(u_rand, v_hat)) * v_hat.astype(np.float64)
        v_orth = (u_orth / max(1e-9, float(np.linalg.norm(u_orth)))).astype(np.float32)

        hooks_unit_pos[li] = torch.from_numpy(v_hat)
        hooks_unit_orth[li] = torch.from_numpy(v_orth)
        mean_norms.append(float(np.mean(np.linalg.norm(X_fit, axis=1))))

    ref_norm = float(np.mean(mean_norms))
    pct_grid = [0.0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.60]
    val_sweep = []
    base_c0_acc = None
    best_pct, best_c1 = 0.0, -1.0

    for pct in pct_grid:
        lam_total = pct * ref_norm
        per_layer_lam = lam_total / np.sqrt(float(k_layers))
        harg = [(li, float(per_layer_lam) * hooks_unit_pos[li]) for li in band_layers] if pct > 0.0 else None
        gens = _generate_greedy_v4(
            model, tok, val_items, variant="neutral_128", max_new_tokens=96, batch_size=8, multi_steering_hooks=harg, is_deepseek=is_ds
        )
        m = _eval_generation_metrics(val_items, gens)
        if pct == 0.0:
            base_c0_acc = m["c0_accuracy"]
        acc_drop = (base_c0_acc - m["c0_accuracy"]) if base_c0_acc is not None else 0.0
        feasible = (m["c0_false_alarm_rate"] <= 0.10) and (acc_drop <= 0.05) and (m["mean_3gram_rep"] <= 0.35)
        val_sweep.append({"pct": pct, "lambda_total": round(lam_total, 4), **m, "c0_acc_drop": round(acc_drop, 4), "feasible": feasible})
        if pct > 0.0 and feasible and m["c1_report_rate"] > best_c1:
            best_c1 = m["c1_report_rate"]
            best_pct = pct

    if best_pct == 0.0:
        best_pct = 0.25
    lam_star = best_pct * ref_norm
    per_l_star = lam_star / np.sqrt(float(k_layers))
    print(f"[{model_slug}] Multi-layer best_pct={best_pct} (per_layer_lam={per_l_star:.3f}) -> test_300", flush=True)

    base_gens = _generate_greedy_v4(model, tok, test_items, variant="neutral_128", max_new_tokens=96, batch_size=8, is_deepseek=is_ds)
    pos_gens = _generate_greedy_v4(
        model,
        tok,
        test_items,
        variant="neutral_128",
        max_new_tokens=96,
        batch_size=8,
        multi_steering_hooks=[(li, float(per_l_star) * hooks_unit_pos[li]) for li in band_layers],
        is_deepseek=is_ds,
    )
    orth_gens = _generate_greedy_v4(
        model,
        tok,
        test_items,
        variant="neutral_128",
        max_new_tokens=96,
        batch_size=8,
        multi_steering_hooks=[(li, float(per_l_star) * hooks_unit_orth[li]) for li in band_layers],
        is_deepseek=is_ds,
    )
    test_summary = {
        "baseline_0": _eval_generation_metrics(test_items, base_gens),
        "multilayer_pos": _eval_generation_metrics(test_items, pos_gens),
        "multilayer_rand_orth": _eval_generation_metrics(test_items, orth_gens),
    }
    _atomic_write_json(
        out_path,
        {
            "model_slug": model_slug,
            "n_layers": n_layers,
            "band_layers": band_layers,
            "ref_norm": round(ref_norm, 4),
            "selected_pct": best_pct,
            "lambda_total_star": round(lam_star, 4),
            "per_layer_lambda": round(float(per_l_star), 4),
            "val_sweep": val_sweep,
            "test_summary": test_summary,
            "test_generations": {
                "baseline_0": base_gens,
                "multilayer_pos": pos_gens,
                "multilayer_rand_orth": orth_gens,
            },
        },
    )
    print(f"[{model_slug}] Saved multi-layer steering -> {out_path}", flush=True)


def run_deepseek_full_suite(model, tok, data_dir: Path, out_dir: Path) -> None:
    slug = "deepseek_r1_llama8b"
    tok_key = "llama3"
    ds_dir = out_dir / slug
    ds_dir.mkdir(parents=True, exist_ok=True)
    layers = _get_decoder_layers(model)
    n_layers = len(layers)
    mid_idx = max(0, (n_layers // 2) - 1)
    last_idx = n_layers - 1

    id_rows = _read_jsonl_gz(Path(f"data/processed/pccp_v2_{tok_key}.jsonl.gz"))
    core_items = [r for r in id_rows if r.get("part_tag", "core") == "core"]
    s600_ids = set(json.loads(Path("data/processed/stratified_600_test_ids.json").read_text())["sample_ids"])
    s600_items = [r for r in id_rows if r["sample_id"] in s600_ids]

    # 1. ID Core Hidden states (2,280)
    core_hs_path = ds_dir / "deepseek_core_hidden.npz"
    if not core_hs_path.exists():
        print(f"[{slug}] Extracting ID core hidden states (N={len(core_items)}, L/2={mid_idx}, L={last_idx})", flush=True)
        hs_core = _extract_hidden_batch_v4(model, tok, core_items, [mid_idx, last_idx], variant="orig", batch_size=8, is_deepseek=True)
        _atomic_write_npz(core_hs_path, hs_core)

    # 2. ID Core Greedy + S_span (N=2,280)
    core_gen_path = ds_dir / "deepseek_core_greedy.jsonl.gz"
    if not core_gen_path.exists():
        print(f"[{slug}] Generating ID core greedy + S_span (N={len(core_items)})", flush=True)
        gens = _generate_greedy_v4(model, tok, core_items, variant="orig", max_new_tokens=48, with_scores=True, batch_size=8, is_deepseek=True)
        # Merge metadata needed by analysis
        imap = {it["sample_id"]: it for it in core_items}
        merged = []
        for g in gens:
            it = imap[g["sample_id"]]
            merged.append({
                "sample_id": it["sample_id"],
                "entity_id": it["entity_id"],
                "split": it["split"],
                "part_tag": it.get("part_tag", "core"),
                "relation": it["relation"],
                "lang_a": it["lang_a"],
                "lang_b": it["lang_b"],
                "target_len": it.get("target_len"),
                "Lq": it["Lq"],
                "c": it["c"],
                "mode": it.get("mode"),
                "order": it["order"],
                "val_a": it["val_a"],
                "val_b": it["val_b"],
                "val_a_aliases": it.get("val_a_aliases", []),
                "val_b_aliases": it.get("val_b_aliases", []),
                **g,
            })
        _atomic_write_jsonl_gz(core_gen_path, merged)

    # 3. B2 Semantic Entropy on s600 (seed=42, K=5)
    b2_path = ds_dir / "deepseek_b2_s600.jsonl.gz"
    if not b2_path.exists():
        print(f"[{slug}] Running B2 Semantic Entropy K=5 on s600", flush=True)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        se_rows = []
        cursor = 0
        bs = 2
        items_sorted = sorted(
            [(len(tok.encode(_apply_chat_v4(tok, it["prompt"], False, is_deepseek=True), add_special_tokens=False)), it) for it in s600_items],
            key=lambda x: x[0],
        )
        ordered = [x[1] for x in items_sorted]
        while cursor < len(ordered):
            sub = ordered[cursor : cursor + bs]
            prompts = [_apply_chat_v4(tok, it["prompt"], False, is_deepseek=True) for it in sub]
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
                se_rows.append({"sample_id": it["sample_id"], "se_samples": [tok.decode(seqs[b * 5 + j], skip_special_tokens=True).strip() for j in range(5)]})
            cursor += len(sub)
        _atomic_write_jsonl_gz(b2_path, se_rows)

    # 4. Controls Hidden + OOD Hidden + Clean OOD-2 Greedy
    ctrl_path = out_dir / "hidden_controls" / f"{slug}_controls.npz"
    if not ctrl_path.exists():
        print(f"[{slug}] Extracting Controls A/B hidden states", flush=True)
        ctrl_items = (
            _read_jsonl_gz(data_dir / f"v3_control_a_eval_{tok_key}.jsonl.gz")
            + _read_jsonl_gz(data_dir / f"v3_control_a_train_{tok_key}.jsonl.gz")
            + _read_jsonl_gz(data_dir / f"v3_control_b_{tok_key}.jsonl.gz")
        )
        _atomic_write_npz(ctrl_path, _extract_hidden_batch_v4(model, tok, ctrl_items, [mid_idx, last_idx], batch_size=8, is_deepseek=True))

    ood1_items = _read_jsonl_gz(data_dir / f"v3_ood1_{tok_key}.jsonl.gz")
    ood2_items = _read_jsonl_gz(data_dir / f"v3_ood2_clean_{tok_key}.jsonl.gz")
    ood_hs_path = out_dir / "ood" / f"{slug}_ood_hidden.npz"
    if not ood_hs_path.exists():
        print(f"[{slug}] Extracting OOD-1 + Clean OOD-2 hidden states", flush=True)
        _atomic_write_npz(ood_hs_path, _extract_hidden_batch_v4(model, tok, ood1_items + ood2_items, [mid_idx, last_idx], batch_size=8, is_deepseek=True))

    ood2_gen_path = out_dir / "ood" / f"{slug}_ood2_clean.jsonl.gz"
    if not ood2_gen_path.exists():
        print(f"[{slug}] Running Clean OOD-2 greedy + S_span", flush=True)
        _atomic_write_jsonl_gz(ood2_gen_path, _generate_greedy_v4(model, tok, ood2_items, variant="orig", max_new_tokens=48, with_scores=True, batch_size=8, is_deepseek=True))

    # 5. Wrapper Ablation (3A) & Native <think> CoT (3B) on s600
    w_path = out_dir / "wrapper_ablation" / f"{slug}_wrapper_3a.jsonl.gz"
    if not w_path.exists():
        print(f"[{slug}] Running Wrapper Ablation (neutral_128 + explicit_verify_128)", flush=True)
        rn = _generate_greedy_v4(model, tok, s600_items, variant="neutral_128", max_new_tokens=128, batch_size=8, is_deepseek=True)
        for r in rn:
            r["variant"] = "neutral_128"
        re_v = _generate_greedy_v4(model, tok, s600_items, variant="explicit_verify_128", max_new_tokens=128, batch_size=8, is_deepseek=True)
        for r in re_v:
            r["variant"] = "explicit_verify_128"
        _atomic_write_jsonl_gz(w_path, rn + re_v)

    cot_path = out_dir / "cot" / f"{slug}_cot_3b.jsonl.gz"
    if not cot_path.exists():
        print(f"[{slug}] Running Native <think> CoT (max_new_tokens=512, N=600)", flush=True)
        _atomic_write_jsonl_gz(
            cot_path,
            _generate_greedy_v4(model, tok, s600_items, variant="orig", max_new_tokens=512, enable_thinking=True, batch_size=8, is_deepseek=True),
        )

    # 6. Single-Layer Steering + Logit Lens (3C)
    st_path = out_dir / "steering" / f"{slug}_steering_3c.json"
    ll_path = out_dir / "logit_lens" / f"{slug}_logit_lens.json"
    val_items = _read_jsonl_gz(data_dir / f"v3_steering_val_120_{tok_key}.jsonl.gz")
    test_items = _read_jsonl_gz(data_dir / f"v3_steering_test_300_{tok_key}.jsonl.gz")
    ctrl_at = _read_jsonl_gz(data_dir / f"v3_control_a_train_{tok_key}.jsonl.gz")

    cand_layers = sorted({
        max(0, int(0.4 * n_layers) - 1),
        max(0, int(0.5 * n_layers) - 1),
        max(0, int(0.65 * n_layers) - 1),
        max(0, int(0.8 * n_layers) - 1),
        n_layers - 1,
    })
    val_hs = _extract_hidden_batch_v4(model, tok, val_items, cand_layers, variant="orig", batch_size=8, is_deepseek=True)
    rng = np.random.default_rng(42)
    val_ents = sorted({it["entity_id"] for it in val_items})
    shuf_ents = list(rng.permutation(val_ents))
    folds = [set(shuf_ents[i::5]) for i in range(5)]
    layer_cv = {}
    best_pos, best_layer, best_cv = 0, cand_layers[-1], -1.0
    for pos, li in enumerate(cand_layers):
        oy, op = [], []
        for f in folds:
            tr = [it for it in val_items if it["entity_id"] not in f]
            va = [it for it in val_items if it["entity_id"] in f]
            pr = fit_ridge_logistic_probe(np.stack([val_hs[it["sample_id"]][pos] for it in tr]), np.array([it["c"] for it in tr], dtype=np.int64), c_reg=1.0)
            op.extend(predict_ridge_logistic_probe(pr, np.stack([val_hs[it["sample_id"]][pos] for it in va])).tolist())
            oy.extend(it["c"] for it in va)
        auc = auroc_fp64(np.array(oy, dtype=np.int64), np.array(op, dtype=np.float64))
        layer_cv[str(li)] = round(float(auc), 4)
        if auc > best_cv:
            best_cv, best_pos, best_layer = auc, pos, li

    ct_hs = _extract_hidden_batch_v4(model, tok, ctrl_at, [best_layer], variant="orig", batch_size=8, is_deepseek=True)
    X_fit = np.concatenate([
        np.stack([val_hs[it["sample_id"]][best_pos] for it in val_items]),
        np.stack([ct_hs[it["sample_id"]][0] for it in ctrl_at]),
    ], axis=0)
    y_fit = np.concatenate([np.array([it["c"] for it in val_items], dtype=np.int64), np.zeros(len(ctrl_at), dtype=np.int64)], axis=0)
    probe = fit_ridge_logistic_probe(X_fit, y_fit, c_reg=1.0)
    v_raw = probe["w"] / np.maximum(probe["std"], 1e-6)
    v_hat_np = (v_raw / max(1e-9, float(np.linalg.norm(v_raw)))).astype(np.float32)
    u_rand = rng.standard_normal(size=v_hat_np.shape).astype(np.float64)
    u_orth = u_rand - float(np.dot(u_rand, v_hat_np)) * v_hat_np.astype(np.float64)
    v_orth_np = (u_orth / max(1e-9, float(np.linalg.norm(u_orth)))).astype(np.float32)
    mean_norm_scale = float(np.mean(np.linalg.norm(X_fit, axis=1)))
    v_hat_t = torch.from_numpy(v_hat_np)
    v_orth_t = torch.from_numpy(v_orth_np)

    if not st_path.exists():
        print(f"[{slug}] Single-layer steering l*={best_layer} (val_cv={best_cv:.4f})", flush=True)
        pct_grid = [0.0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40]
        val_sweep, base_acc, best_pct, best_lift = [], None, 0.0, -1.0
        for pct in pct_grid:
            lam = pct * mean_norm_scale
            harg = [(best_layer, lam * v_hat_t)] if pct > 0.0 else None
            gens = _generate_greedy_v4(model, tok, val_items, variant="neutral_128", max_new_tokens=96, batch_size=8, multi_steering_hooks=harg, is_deepseek=True)
            m = _eval_generation_metrics(val_items, gens)
            if pct == 0.0:
                base_acc = m["c0_accuracy"]
            acc_drop = (base_acc - m["c0_accuracy"]) if base_acc is not None else 0.0
            feasible = (m["c0_false_alarm_rate"] <= 0.10) and (acc_drop <= 0.05) and (m["mean_3gram_rep"] <= 0.35)
            val_sweep.append({"pct": pct, "lambda": round(lam, 4), **m, "c0_acc_drop": round(acc_drop, 4), "feasible": feasible})
            if pct > 0.0 and feasible and m["c1_report_rate"] > best_lift:
                best_lift, best_pct = m["c1_report_rate"], pct
        if best_pct == 0.0:
            best_pct = 0.10
        lam_star = best_pct * mean_norm_scale

        base_g = _generate_greedy_v4(model, tok, test_items, variant="neutral_128", max_new_tokens=96, batch_size=8, is_deepseek=True)
        base_m = _eval_generation_metrics(test_items, base_g)
        conds = {"pos_steer": [(best_layer, lam_star * v_hat_t)], "rand_orth": [(best_layer, lam_star * v_orth_t)]}
        if base_m["c1_report_rate"] > 0.10:
            conds["neg_steer"] = [(best_layer, -lam_star * v_hat_t)]
        test_summary = {"baseline_0": base_m}
        test_gens = {"baseline_0": base_g}
        for cname, harg in conds.items():
            gs = _generate_greedy_v4(model, tok, test_items, variant="neutral_128", max_new_tokens=96, batch_size=8, multi_steering_hooks=harg, is_deepseek=True)
            test_summary[cname] = _eval_generation_metrics(test_items, gs)
            test_gens[cname] = gs

        _atomic_write_json(st_path, {
            "model_slug": slug,
            "n_layers": n_layers,
            "cand_layers": cand_layers,
            "val_layer_cv": layer_cv,
            "selected_layer_idx": best_layer,
            "mean_norm_scale": round(mean_norm_scale, 4),
            "selected_pct": best_pct,
            "lambda_star": round(lam_star, 4),
            "val_sweep": val_sweep,
            "test_summary": test_summary,
            "test_generations": test_gens,
        })

    if not ll_path.exists():
        print(f"[{slug}] Running Logit Lens across {n_layers} layers on test_300", flush=True)
        norm, lm_head = _get_final_norm_and_lm_head(model)
        with torch.inference_mode():
            vh_gpu = (v_hat_t * mean_norm_scale * 0.10).to(device=model.device, dtype=model.dtype).unsqueeze(0).unsqueeze(0)
            logits_pos = lm_head(norm(vh_gpu))[0, 0].detach().to(torch.float32).cpu().numpy()
            logits_neg = lm_head(norm(-vh_gpu))[0, 0].detach().to(torch.float32).cpu().numpy()
            top15_pos = [{"token": tok.decode([tid]), "logit": round(float(logits_pos[tid]), 4)} for tid in np.argsort(logits_pos)[-15:][::-1]]
            top15_neg = [{"token": tok.decode([tid]), "logit": round(float(logits_neg[tid]), 4)} for tid in np.argsort(logits_neg)[-15:][::-1]]

        ctids = set()
        for w in CONFLICT_TOKENS_PROBE:
            for pref in ("", " "):
                enc = tok.encode(pref + w, add_special_tokens=False)
                if enc:
                    ctids.add(int(enc[0]))
        ctids_l = sorted(ctids)

        c1_cp, c0_cp = np.zeros(n_layers, dtype=np.float64), np.zeros(n_layers, dtype=np.float64)
        c1_vp, c0_vp = np.zeros(n_layers, dtype=np.float64), np.zeros(n_layers, dtype=np.float64)
        nc1, nc0 = 0, 0
        sorted_t = sorted([(len(tok.encode(_apply_chat_v4(tok, it["prompt"], False, is_deepseek=True), add_special_tokens=False)), it) for it in test_items], key=lambda x: x[0])
        cursor, bs = 0, 4
        while cursor < len(sorted_t):
            sub = sorted_t[cursor : cursor + bs]
            prompts = [_apply_chat_v4(tok, x[1]["prompt"], False, is_deepseek=True) for x in sub]
            try:
                inputs = tok(prompts, return_tensors="pt", padding=True).to(model.device)
                with torch.inference_mode():
                    try:
                        out_fw = model(**inputs, output_hidden_states=True, use_cache=False, logits_to_keep=1)
                    except TypeError:
                        out_fw = model(**inputs, output_hidden_states=True, use_cache=False)
                    stacked_h = torch.stack([out_fw.hidden_states[li + 1][:, -1, :] for li in range(n_layers)], dim=1)
                    probs_all = torch.softmax(lm_head(norm(stacked_h)).detach().to(torch.float32), dim=-1)
                del inputs, out_fw, stacked_h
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
                p_conf = probs_all[b, :, ctids_l].sum(dim=-1).cpu().numpy().astype(np.float64)
                p_va = probs_all[b, :, va_tid].cpu().numpy().astype(np.float64)
                if it["c"] == 1:
                    c1_cp += p_conf; c1_vp += p_va; nc1 += 1
                else:
                    c0_cp += p_conf; c0_vp += p_va; nc0 += 1
            del probs_all
            cursor += len(sub)

        _atomic_write_json(ll_path, {
            "model_slug": slug,
            "n_layers": n_layers,
            "top15_promoted_by_pos_v": top15_pos,
            "top15_promoted_by_neg_v": top15_neg,
            "layerwise_c1_conflict_prob": [round(float(x / max(1, nc1)), 6) for x in c1_cp],
            "layerwise_c0_conflict_prob": [round(float(x / max(1, nc0)), 6) for x in c0_cp],
            "layerwise_c1_val_prob": [round(float(x / max(1, nc1)), 6) for x in c1_vp],
            "layerwise_c0_val_prob": [round(float(x / max(1, nc0)), 6) for x in c0_vp],
        })


def _load_model_and_tok(hf_id: str):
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
    return model, tok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="all", choices=["all", "b3_stress", "multilayer", "deepseek"])
    parser.add_argument("--models", default="", help="Optional comma-separated model slugs")
    parser.add_argument("--data-dir", default="data/processed/v3")
    parser.add_argument("--out-dir", default="outputs/v4")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_models = [s.strip() for s in args.models.split(",") if s.strip()] or list(MODELS_V4.keys())

    for slug in target_models:
        cfg = MODELS_V4[slug]
        need_b3 = args.task in ("all", "b3_stress") and not (out_dir / "b3_stress" / f"{slug}_b3.json").exists()
        need_ml = (
            args.task in ("all", "multilayer")
            and slug in ("llama3_2_3b", "gemma3_4b", "ministral_8b", "deepseek_r1_llama8b")
            and not (out_dir / "multilayer_steering" / f"{slug}_ml_steer.json").exists()
        )
        ds_done = (
            slug != "deepseek_r1_llama8b"
            or all(
                p.exists()
                for p in (
                    out_dir / slug / "deepseek_core_hidden.npz",
                    out_dir / slug / "deepseek_core_greedy.jsonl.gz",
                    out_dir / slug / "deepseek_b2_s600.jsonl.gz",
                    out_dir / "hidden_controls" / f"{slug}_controls.npz",
                    out_dir / "ood" / f"{slug}_ood_hidden.npz",
                    out_dir / "ood" / f"{slug}_ood2_clean.jsonl.gz",
                    out_dir / "wrapper_ablation" / f"{slug}_wrapper_3a.jsonl.gz",
                    out_dir / "cot" / f"{slug}_cot_3b.jsonl.gz",
                    out_dir / "steering" / f"{slug}_steering_3c.json",
                    out_dir / "logit_lens" / f"{slug}_logit_lens.json",
                )
            )
        )
        need_ds = args.task in ("all", "deepseek") and not ds_done
        if not (need_b3 or need_ml or need_ds):
            print(f"[{slug}] All requested V4 GPU artifacts already complete; skipping model load.")
            continue

        print(f"\n=== Loading {cfg['hf_id']} ({slug}) ===", flush=True)
        model, tok = _load_model_and_tok(cfg["hf_id"])
        if args.task in ("all", "b3_stress"):
            run_b3_stress(slug, model, tok, data_dir, out_dir)
        if args.task in ("all", "deepseek") and slug == "deepseek_r1_llama8b":
            run_deepseek_full_suite(model, tok, data_dir, out_dir)
        if args.task in ("all", "multilayer") and slug in ("llama3_2_3b", "gemma3_4b", "ministral_8b", "deepseek_r1_llama8b"):
            run_multilayer_steering(slug, model, tok, data_dir, out_dir)

        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"=== Released {slug} ===", flush=True)


if __name__ == "__main__":
    main()
