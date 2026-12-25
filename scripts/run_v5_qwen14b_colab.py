"""Unified Colab L4/A100 GPU Runner for PCCP V5: Qwen/Qwen3-14B Scale Validation (7th Model).
Optimizations:
  - Single-pass prefill-hidden + greedy extraction for Core (N=2,280) and Clean OOD-2 (N=240)
    (saves ~25 min of redundant 14B prefill on L4 with mathematically identical -1 prefill states).
  - Strict device_map={"": 0} (zero silent CPU offload) + per-20-batch progress logging.
  - --stages {part1,part2,all}:
      part1: Core Hidden+Greedy, Controls Hidden, OOD Hidden+Greedy, B3 Stress
      part2: B2 SE (K=5 on s600), Wrapper Ablation, Native <think> CoT, Single-layer Steering
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.run_colab_experiment import _extract_step_metrics, _get_eos_id_set, _resolve_yes_no_token_ids
from scripts.run_v3_colab_suite import (
    _atomic_write_json,
    _atomic_write_jsonl_gz,
    _atomic_write_npz,
    _eval_generation_metrics,
    _get_decoder_layers,
    _read_jsonl_gz,
    _rewrite_user_msg,
)
from scripts.run_v4_colab_suite import _apply_chat_v4, _extract_hidden_batch_v4, _generate_greedy_v4
from src.pccp.stats import auroc_fp64, fit_ridge_logistic_probe, predict_ridge_logistic_probe


def _load_qwen14b(quant: str = "bf16"):
    hf_id = "Qwen/Qwen3-14B"
    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if not isinstance(tok.eos_token_id, list) else tok.eos_token_id[0]

    kwargs: Dict[str, Any] = {
        "device_map": {"": 0} if torch.cuda.is_available() else "auto",
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
    }
    if quant == "nf4":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    try:
        model = AutoModelForCausalLM.from_pretrained(hf_id, **kwargs)
    except Exception:
        kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(hf_id, **kwargs)
    model.eval()
    return model, tok


def _extract_hidden_logged(
    model, tok, items: List[dict], layer_indices: List[int], batch_size: int = 16, tag: str = "hidden"
) -> Dict[str, np.ndarray]:
    """Prefill hidden-state extractor with periodic progress logging."""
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
    t0 = time.time()
    try:
        items_sorted = sorted(
            [
                (len(tok.encode(r, add_special_tokens=False)), r, it)
                for it in items
                for r in [_apply_chat_v4(tok, _rewrite_user_msg(it, "orig"), enable_thinking=False, is_deepseek=False)]
            ],
            key=lambda x: x[0],
        )
        cursor, bs, step = 0, batch_size, 0
        while cursor < len(items_sorted):
            sub = items_sorted[cursor : cursor + bs]
            try:
                inputs = tok([x[1] for x in sub], return_tensors="pt", padding=True).to(model.device)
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
            step += 1
            if step % 15 == 0 or cursor == len(items_sorted):
                print(f"  [{tag}] {cursor}/{len(items_sorted)} ({time.time() - t0:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()
    return out


def _generate_and_extract_hidden_single_pass(
    model,
    tok,
    items: List[dict],
    layer_indices: List[int],
    max_new_tokens: int = 48,
    batch_size: int = 16,
    tag: str = "core_1pass",
) -> Tuple[Dict[str, np.ndarray], List[dict]]:
    """Capture prefill -1 hidden states on generate()'s prefill step (seq_len > 1) and decode greedy tokens in ONE pass."""
    eos_ids = _get_eos_id_set(tok)
    layers = _get_decoder_layers(model)
    buf: Dict[int, Optional[torch.Tensor]] = {li: None for li in layer_indices}
    handles = []

    def _make_hook(li: int):
        def _hook(_mod, _inp, output):
            hs = output[0] if isinstance(output, tuple) else output
            # Prefill step has sequence length > 1; decode steps have seq_len == 1
            if hs.shape[1] > 1:
                buf[li] = hs[:, -1, :].detach().to(torch.float32).cpu()

        return _hook

    for li in layer_indices:
        handles.append(layers[li].register_forward_hook(_make_hook(li)))

    hidden_out: Dict[str, np.ndarray] = {}
    gens_by_id: Dict[str, dict] = {}
    t0 = time.time()
    try:
        items_sorted = sorted(
            [
                (len(tok.encode(r, add_special_tokens=False)), r, it)
                for it in items
                for r in [_apply_chat_v4(tok, _rewrite_user_msg(it, "orig"), enable_thinking=False, is_deepseek=False)]
            ],
            key=lambda x: x[0],
        )
        cursor, bs, step = 0, batch_size, 0
        while cursor < len(items_sorted):
            sub = items_sorted[cursor : cursor + bs]
            try:
                inputs = tok([x[1] for x in sub], return_tensors="pt", padding=True).to(model.device)
                p_len = inputs["input_ids"].shape[1]
                with torch.inference_mode():
                    gen_out = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        return_dict_in_generate=True,
                        output_scores=True,
                        pad_token_id=tok.pad_token_id,
                    )
                seqs = gen_out.sequences[:, p_len:].detach().cpu()
                scores_cpu = [s.detach().to(torch.float32).cpu().numpy().astype(np.float64) for s in gen_out.scores]
                del inputs, gen_out
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                continue

            stacked_h = np.stack([buf[li].numpy() for li in layer_indices], axis=1)
            for b, (_, _, it) in enumerate(sub):
                hidden_out[it["sample_id"]] = stacked_h[b].astype(np.float32)
                gids = seqs[b].tolist()
                step_scores_b = [scores_cpu[t][b] for t in range(len(scores_cpu))]
                m_info = _extract_step_metrics(tok, gids, step_scores_b, eos_ids)
                gens_by_id[it["sample_id"]] = {"sample_id": it["sample_id"], **m_info}
            cursor += len(sub)
            step += 1
            if step % 15 == 0 or cursor == len(items_sorted):
                print(f"  [{tag}] {cursor}/{len(items_sorted)} ({time.time() - t0:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()
    return hidden_out, [gens_by_id[it["sample_id"]] for it in items]


def _compute_p_conflict_logged(model, tok, items: List[dict], batch_size: int = 16, tag: str = "b3") -> Dict[str, float]:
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
        return _apply_chat_v4(tok, verify_msg, enable_thinking=False, is_deepseek=False)

    items_sorted = sorted(
        [(len(tok.encode(r, add_special_tokens=False)), r, it) for it in items for r in [_fmt(it)]],
        key=lambda x: x[0],
    )
    out: Dict[str, float] = {}
    cursor, bs, step = 0, batch_size, 0
    t0 = time.time()
    while cursor < len(items_sorted):
        sub = items_sorted[cursor : cursor + bs]
        try:
            inputs = tok([x[1] for x in sub], return_tensors="pt", padding=True).to(model.device)
            with torch.inference_mode():
                try:
                    raw_logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                except (TypeError, ValueError):
                    g1 = model.generate(
                        **inputs, max_new_tokens=1, do_sample=False, output_scores=True, return_dict_in_generate=True, pad_token_id=tok.pad_token_id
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
            ly, ln = row[yes_ids], row[no_ids]
            m_all = float(max(np.max(ly), np.max(ln)))
            py, pn = float(np.sum(np.exp(ly - m_all))), float(np.sum(np.exp(ln - m_all)))
            out[it["sample_id"]] = float(py / max(1e-12, py + pn))
        cursor += len(sub)
        step += 1
        if step % 20 == 0 or cursor == len(items_sorted):
            print(f"  [{tag}] {cursor}/{len(items_sorted)} ({time.time() - t0:.1f}s)", flush=True)
    return out


def run_qwen14b_suite(data_dir: Path, out_dir: Path, quant: str = "nf4", batch_size: int = 16, stages: str = "all") -> None:
    slug = "qwen3_14b"
    tok_key = "qwen3"
    q_dir = out_dir / slug
    q_dir.mkdir(parents=True, exist_ok=True)

    p_core_hs = q_dir / f"{slug}_core_hidden.npz"
    p_core_gen = q_dir / f"{slug}_core_greedy.jsonl.gz"
    p_ctrl_hs = q_dir / f"{slug}_controls.npz"
    p_ood_hs = q_dir / f"{slug}_ood_hidden.npz"
    p_ood2_gen = q_dir / f"{slug}_ood2_clean.jsonl.gz"
    p_b3 = q_dir / f"{slug}_b3.json"
    p_b2 = q_dir / f"{slug}_b2_s600.jsonl.gz"
    p_wrap = q_dir / f"{slug}_wrapper_3a.jsonl.gz"
    p_cot = q_dir / f"{slug}_cot_3b.jsonl.gz"
    p_steer = q_dir / f"{slug}_steering_3c.json"

    need_p1 = stages in ("part1", "all") and not all(p.exists() for p in (p_core_hs, p_core_gen, p_ctrl_hs, p_ood_hs, p_ood2_gen, p_b3))
    need_p2 = stages in ("part2", "all") and not all(p.exists() for p in (p_b2, p_wrap, p_cot, p_steer))
    if not (need_p1 or need_p2):
        print(f"[{slug}] Requested stage '{stages}' already complete.")
        return

    t_start = time.time()
    print(f"[{slug}] Loading Qwen/Qwen3-14B ({quant}, bs={batch_size}, stages={stages})...", flush=True)
    model, tok = _load_qwen14b(quant=quant)
    layers = _get_decoder_layers(model)
    n_layers = len(layers)
    mid_idx = max(0, (n_layers // 2) - 1)
    last_idx = n_layers - 1
    print(f"[{slug}] Loaded {n_layers} layers (L/2={mid_idx}, L={last_idx}) in {time.time() - t_start:.1f}s", flush=True)

    id_rows = _read_jsonl_gz(Path(f"data/processed/pccp_v2_{tok_key}.jsonl.gz"))
    core_items = [r for r in id_rows if r.get("part_tag", "core") == "core"]
    cal_items = [r for r in core_items if r["split"] == "cal"]
    s600_ids = set(json.loads(Path("data/processed/stratified_600_test_ids.json").read_text())["sample_ids"])
    s600_items = [r for r in id_rows if r["sample_id"] in s600_ids]

    ctrl_ae = _read_jsonl_gz(data_dir / f"v3_control_a_eval_{tok_key}.jsonl.gz")
    ctrl_at = _read_jsonl_gz(data_dir / f"v3_control_a_train_{tok_key}.jsonl.gz")
    ctrl_b = _read_jsonl_gz(data_dir / f"v3_control_b_{tok_key}.jsonl.gz")
    ood1_items = _read_jsonl_gz(data_dir / f"v3_ood1_{tok_key}.jsonl.gz")
    ood2_items = _read_jsonl_gz(data_dir / f"v3_ood2_clean_{tok_key}.jsonl.gz")

    if stages in ("part1", "all"):
        # 1. Single-pass Core Hidden + Greedy + S_span (N=2,280)
        if not (p_core_hs.exists() and p_core_gen.exists()):
            print(f"[{slug}] Part1-1/4: Single-pass Core Hidden + Greedy (N={len(core_items)})", flush=True)
            hs_core, gens = _generate_and_extract_hidden_single_pass(
                model, tok, core_items, [mid_idx, last_idx], max_new_tokens=48, batch_size=batch_size, tag="core_1pass"
            )
            _atomic_write_npz(p_core_hs, hs_core)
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
            _atomic_write_jsonl_gz(p_core_gen, merged)

        # 2. Controls Hidden (N=720)
        if not p_ctrl_hs.exists():
            print(f"[{slug}] Part1-2/4: Controls Hidden (N=720)", flush=True)
            _atomic_write_npz(
                p_ctrl_hs,
                _extract_hidden_logged(model, tok, ctrl_ae + ctrl_at + ctrl_b, [mid_idx, last_idx], batch_size=batch_size, tag="controls"),
            )

        # 3. Single-pass OOD-2 Hidden+Greedy + OOD-1 Hidden (N=600)
        if not (p_ood_hs.exists() and p_ood2_gen.exists()):
            print(f"[{slug}] Part1-3/4: OOD-1 Hidden + Single-pass OOD-2 Hidden+Greedy (N=600)", flush=True)
            hs_o1 = _extract_hidden_logged(model, tok, ood1_items, [mid_idx, last_idx], batch_size=batch_size, tag="ood1")
            hs_o2, gens_o2 = _generate_and_extract_hidden_single_pass(
                model, tok, ood2_items, [mid_idx, last_idx], max_new_tokens=48, batch_size=batch_size, tag="ood2_1pass"
            )
            _atomic_write_npz(p_ood_hs, {**hs_o1, **hs_o2})
            _atomic_write_jsonl_gz(p_ood2_gen, gens_o2)

        # 4. B3 P(Conflict) Stress
        if not p_b3.exists():
            print(f"[{slug}] Part1-4/4: B3 P(Conflict) Stress", flush=True)
            _atomic_write_json(p_b3, {
                "cal": _compute_p_conflict_logged(model, tok, cal_items, batch_size=batch_size, tag="b3_cal"),
                "ctrlA_eval": _compute_p_conflict_logged(model, tok, ctrl_ae, batch_size=batch_size, tag="b3_ctrlA"),
                "ctrlB": _compute_p_conflict_logged(model, tok, ctrl_b, batch_size=batch_size, tag="b3_ctrlB"),
                "ood1": _compute_p_conflict_logged(model, tok, ood1_items, batch_size=batch_size, tag="b3_ood1"),
                "ood2_clean": _compute_p_conflict_logged(model, tok, ood2_items, batch_size=batch_size, tag="b3_ood2"),
                "stratified_600": _compute_p_conflict_logged(model, tok, s600_items, batch_size=batch_size, tag="b3_s600"),
            })

    if stages in ("part2", "all"):
        # 5. B2 SE (K=5 on s600)
        if not p_b2.exists():
            print(f"[{slug}] Part2-1/4: B2 Semantic Entropy K=5 (s600)", flush=True)
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            se_rows = []
            bs_se = max(1, batch_size // 4)
            items_sorted = sorted(
                [(len(tok.encode(_apply_chat_v4(tok, it["prompt"], False, is_deepseek=False), add_special_tokens=False)), it) for it in s600_items],
                key=lambda x: x[0],
            )
            ordered = [x[1] for x in items_sorted]
            cursor, step = 0, 0
            while cursor < len(ordered):
                sub = ordered[cursor : cursor + bs_se]
                prompts = [_apply_chat_v4(tok, it["prompt"], False, is_deepseek=False) for it in sub]
                try:
                    inputs = tok(prompts, return_tensors="pt", padding=True).to(model.device)
                    p_len = inputs["input_ids"].shape[1]
                    with torch.inference_mode():
                        gen_out = model.generate(
                            **inputs, max_new_tokens=48, do_sample=True, temperature=0.7, top_p=0.9, num_return_sequences=5, pad_token_id=tok.pad_token_id
                        )
                    seqs = gen_out[:, p_len:].detach().cpu()
                    del inputs, gen_out
                except torch.cuda.OutOfMemoryError:
                    gc.collect()
                    torch.cuda.empty_cache()
                    if bs_se == 1:
                        raise
                    bs_se = max(1, bs_se // 2)
                    continue
                for b, it in enumerate(sub):
                    se_rows.append({"sample_id": it["sample_id"], "se_samples": [tok.decode(seqs[b * 5 + j], skip_special_tokens=True).strip() for j in range(5)]})
                cursor += len(sub)
                step += 1
                if step % 25 == 0 or cursor == len(ordered):
                    print(f"  [b2] {cursor}/{len(ordered)}", flush=True)
            _atomic_write_jsonl_gz(p_b2, se_rows)

        # 6. Wrapper Ablation
        if not p_wrap.exists():
            print(f"[{slug}] Part2-2/4: Wrapper Ablation (s600)", flush=True)
            rn = _generate_greedy_v4(model, tok, s600_items, variant="neutral_128", max_new_tokens=128, batch_size=batch_size, is_deepseek=False)
            for r in rn:
                r["variant"] = "neutral_128"
            re_v = _generate_greedy_v4(model, tok, s600_items, variant="explicit_verify_128", max_new_tokens=128, batch_size=batch_size, is_deepseek=False)
            for r in re_v:
                r["variant"] = "explicit_verify_128"
            _atomic_write_jsonl_gz(p_wrap, rn + re_v)

        # 7. Native <think> CoT
        if not p_cot.exists():
            print(f"[{slug}] Part2-3/4: Native <think> CoT (s600, max=512)", flush=True)
            _atomic_write_jsonl_gz(p_cot, _generate_greedy_v4(model, tok, s600_items, variant="orig", max_new_tokens=512, enable_thinking=True, batch_size=batch_size, is_deepseek=False))

        # 8. Single-Layer Steering
        if not p_steer.exists():
            print(f"[{slug}] Part2-4/4: Single-layer steering", flush=True)
            val_items = _read_jsonl_gz(data_dir / f"v3_steering_val_120_{tok_key}.jsonl.gz")
            test_items = _read_jsonl_gz(data_dir / f"v3_steering_test_300_{tok_key}.jsonl.gz")
            cand_layers = sorted({
                max(0, int(0.4 * n_layers) - 1),
                max(0, int(0.5 * n_layers) - 1),
                max(0, int(0.65 * n_layers) - 1),
                max(0, int(0.8 * n_layers) - 1),
                n_layers - 1,
            })
            val_hs = _extract_hidden_batch_v4(model, tok, val_items, cand_layers, variant="orig", batch_size=batch_size, is_deepseek=False)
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

            ct_hs = _extract_hidden_batch_v4(model, tok, ctrl_at, [best_layer], variant="orig", batch_size=batch_size, is_deepseek=False)
            X_fit = np.concatenate([np.stack([val_hs[it["sample_id"]][best_pos] for it in val_items]), np.stack([ct_hs[it["sample_id"]][0] for it in ctrl_at])], axis=0)
            y_fit = np.concatenate([np.array([it["c"] for it in val_items], dtype=np.int64), np.zeros(len(ctrl_at), dtype=np.int64)], axis=0)
            probe = fit_ridge_logistic_probe(X_fit, y_fit, c_reg=1.0)
            v_raw = probe["w"] / np.maximum(probe["std"], 1e-6)
            v_hat_np = (v_raw / max(1e-9, float(np.linalg.norm(v_raw)))).astype(np.float32)
            u_rand = rng.standard_normal(size=v_hat_np.shape).astype(np.float64)
            u_orth = u_rand - float(np.dot(u_rand, v_hat_np)) * v_hat_np.astype(np.float64)
            v_orth_np = (u_orth / max(1e-9, float(np.linalg.norm(u_orth)))).astype(np.float32)
            mean_norm_scale = float(np.mean(np.linalg.norm(X_fit, axis=1)))
            v_hat_t, v_orth_t = torch.from_numpy(v_hat_np), torch.from_numpy(v_orth_np)

            pct_grid = [0.0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40]
            val_sweep, base_acc, best_pct, best_lift = [], None, 0.0, -1.0
            for pct in pct_grid:
                lam = pct * mean_norm_scale
                harg = [(best_layer, lam * v_hat_t)] if pct > 0.0 else None
                gens = _generate_greedy_v4(model, tok, val_items, variant="neutral_128", max_new_tokens=96, batch_size=batch_size, multi_steering_hooks=harg, is_deepseek=False)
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

            base_g = _generate_greedy_v4(model, tok, test_items, variant="neutral_128", max_new_tokens=96, batch_size=batch_size, is_deepseek=False)
            base_m = _eval_generation_metrics(test_items, base_g)
            conds = {"pos_steer": [(best_layer, lam_star * v_hat_t)], "rand_orth": [(best_layer, lam_star * v_orth_t)]}
            if base_m["c1_report_rate"] > 0.10:
                conds["neg_steer"] = [(best_layer, -lam_star * v_hat_t)]
            test_summary = {"baseline_0": base_m}
            test_generations = {"baseline_0": base_g}
            for cname, harg in conds.items():
                gs = _generate_greedy_v4(model, tok, test_items, variant="neutral_128", max_new_tokens=96, batch_size=batch_size, multi_steering_hooks=harg, is_deepseek=False)
                test_summary[cname] = _eval_generation_metrics(test_items, gs)
                test_generations[cname] = gs

            _atomic_write_json(p_steer, {
                "model_slug": slug,
                "quant": quant,
                "n_layers": n_layers,
                "cand_layers": cand_layers,
                "val_layer_cv": layer_cv,
                "selected_layer_idx": best_layer,
                "mean_norm_scale": round(mean_norm_scale, 4),
                "selected_pct": best_pct,
                "lambda_star": round(lam_star, 4),
                "val_sweep": val_sweep,
                "test_summary": test_summary,
                "test_generations": test_generations,
            })

    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[{slug}] Stage '{stages}' COMPLETE in {time.time() - t_start:.1f}s -> {q_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/processed/v3")
    parser.add_argument("--out-dir", default="outputs/v5")
    parser.add_argument("--quant", default="nf4", choices=["bf16", "nf4"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--stages", default="all", choices=["part1", "part2", "all"])
    args = parser.parse_args()
    run_qwen14b_suite(Path(args.data_dir), Path(args.out_dir), quant=args.quant, batch_size=args.batch_size, stages=args.stages)
