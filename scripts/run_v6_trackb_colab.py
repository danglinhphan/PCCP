"""Unified Track B Colab A100 GPU Runner for PCCP V6:
1. controls_and_ml: Unprefixed Control A/B prefill hidden states (N=720) & B3 P(Conflict) across
   the 6 3B-8B BF16 models, plus Multi-Layer Distributed Steering (with pct=0.02 & test_generations)
   for Gemma-3-4B-IT, Llama-3.2-3B-Instruct, Ministral-8B, and DeepSeek-R1-Llama-8B.
2. qwen14b_p1 / qwen14b_p2: Native bfloat16 Qwen/Qwen3-14B full suite on unprefixed controls,
   core ID, OOD, B2, B3, wrapper, <think>, and single-layer steering (with test_generations).
"""
import argparse
import gc
import sys
import time
from pathlib import Path

import torch

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.run_v3_colab_suite import (
    _atomic_write_json,
    _atomic_write_npz,
    _get_decoder_layers,
    _read_jsonl_gz,
)
from scripts.run_v4_colab_suite import (
    MODELS_V4,
    _compute_p_conflict_v4,
    _extract_hidden_batch_v4,
    _load_model_and_tok,
    run_multilayer_steering,
)
from scripts.run_v5_qwen14b_colab import (
    _compute_p_conflict_logged,
    _extract_hidden_logged,
    _load_qwen14b,
    run_qwen14b_suite,
)
from scripts.run_v4_colab_suite import _eval_generation_metrics, _generate_greedy_v4
from src.pccp.stats import auroc_fp64, fit_ridge_logistic_probe, predict_ridge_logistic_probe

MODELS_3B_8B = (
    "qwen3_4b",
    "qwen3_8b",
    "deepseek_r1_llama8b",
    "gemma3_4b",
    "llama3_2_3b",
    "ministral_8b",
)
MULTILAYER_MODELS = frozenset({
    "gemma3_4b",
    "llama3_2_3b",
    "ministral_8b",
    "deepseek_r1_llama8b",
})


def run_controls_and_ml(data_dir: Path, out_dir: Path) -> None:
    ctrl_dir = out_dir / "unprefixed_controls"
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    ml_dir = out_dir / "multilayer_steering"
    ml_dir.mkdir(parents=True, exist_ok=True)

    for slug in MODELS_3B_8B:
        cfg = MODELS_V4[slug]
        tok_key = cfg["tok_key"]
        is_ds = cfg["is_deepseek"]

        p_hs = ctrl_dir / f"{slug}_controls.npz"
        p_b3 = ctrl_dir / f"{slug}_b3_controls.json"
        p_ml = ml_dir / f"{slug}_ml_steer.json"

        need_hs = not p_hs.exists()
        need_b3 = not p_b3.exists()
        need_ml = (slug in MULTILAYER_MODELS) and not p_ml.exists()
        if not (need_hs or need_b3 or need_ml):
            print(f"[{slug}] [SKIP] All Track B stage-1 artifacts already complete.", flush=True)
            continue

        t0 = time.time()
        print(f"\n=== [{slug}] Loading {cfg['hf_id']} (bfloat16) ===", flush=True)
        model, tok = _load_model_and_tok(cfg["hf_id"])

        ctrl_ae = _read_jsonl_gz(data_dir / f"v3_control_a_eval_{tok_key}.jsonl.gz")
        ctrl_at = _read_jsonl_gz(data_dir / f"v3_control_a_train_{tok_key}.jsonl.gz")
        ctrl_b = _read_jsonl_gz(data_dir / f"v3_control_b_{tok_key}.jsonl.gz")

        if need_hs:
            layers = _get_decoder_layers(model)
            n_layers = len(layers)
            mid_idx = max(0, (n_layers // 2) - 1)
            last_idx = n_layers - 1
            all_ctrl = ctrl_ae + ctrl_at + ctrl_b
            print(f"[{slug}] Extracting unprefixed Control A/B hidden (N={len(all_ctrl)}, L/2={mid_idx}, L={last_idx})", flush=True)
            hs = _extract_hidden_batch_v4(
                model, tok, all_ctrl, [mid_idx, last_idx], variant="orig", batch_size=8, is_deepseek=is_ds
            )
            _atomic_write_npz(p_hs, hs)
            print(f"[{slug}] Saved unprefixed controls hidden -> {p_hs}", flush=True)

        if need_b3:
            print(f"[{slug}] Computing unprefixed B3 P(Conflict) on ctrlAE({len(ctrl_ae)}) + ctrlB({len(ctrl_b)})", flush=True)
            b3_res = {
                "ctrlA_eval": _compute_p_conflict_v4(model, tok, ctrl_ae, batch_size=8, is_deepseek=is_ds),
                "ctrlB": _compute_p_conflict_v4(model, tok, ctrl_b, batch_size=8, is_deepseek=is_ds),
            }
            _atomic_write_json(p_b3, b3_res)
            print(f"[{slug}] Saved unprefixed B3 controls -> {p_b3}", flush=True)

        if need_ml:
            run_multilayer_steering(slug, model, tok, data_dir=data_dir, out_dir=out_dir)

        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"=== [{slug}] Released in {time.time() - t0:.1f}s ===", flush=True)


def run_qwen14b_nf4_unprefixed(data_dir: Path, out_dir: Path, batch_size: int = 8) -> None:
    """Lean L4 NF4 fallback: unprefixed Control A/B hidden + B3 + single-layer steering with test_generations."""
    import numpy as np

    slug = "qwen3_14b"
    tok_key = "qwen3"
    ctrl_dir = out_dir / "unprefixed_controls"
    ctrl_dir.mkdir(parents=True, exist_ok=True)

    p_hs = ctrl_dir / f"{slug}_controls.npz"
    p_b3 = ctrl_dir / f"{slug}_b3_controls.json"
    p_steer = ctrl_dir / f"{slug}_nf4_steering_3c.json"
    if p_hs.exists() and p_b3.exists() and p_steer.exists():
        print(f"[{slug}] [SKIP] NF4 unprefixed fallback artifacts already complete.", flush=True)
        return

    t0 = time.time()
    print(f"[{slug}] Loading Qwen/Qwen3-14B (nf4 fallback, bs={batch_size})...", flush=True)
    model, tok = _load_qwen14b(quant="nf4")
    layers = _get_decoder_layers(model)
    n_layers = len(layers)
    mid_idx = max(0, (n_layers // 2) - 1)
    last_idx = n_layers - 1

    ctrl_ae = _read_jsonl_gz(data_dir / f"v3_control_a_eval_{tok_key}.jsonl.gz")
    ctrl_at = _read_jsonl_gz(data_dir / f"v3_control_a_train_{tok_key}.jsonl.gz")
    ctrl_b = _read_jsonl_gz(data_dir / f"v3_control_b_{tok_key}.jsonl.gz")

    if not p_hs.exists():
        hs = _extract_hidden_logged(model, tok, ctrl_ae + ctrl_at + ctrl_b, [mid_idx, last_idx], batch_size=batch_size, tag="q14b_ctrl")
        _atomic_write_npz(p_hs, hs)

    if not p_b3.exists():
        b3_res = {
            "ctrlA_eval": _compute_p_conflict_logged(model, tok, ctrl_ae, batch_size=batch_size, tag="q14b_b3_ae"),
            "ctrlB": _compute_p_conflict_logged(model, tok, ctrl_b, batch_size=batch_size, tag="q14b_b3_b"),
        }
        _atomic_write_json(p_b3, b3_res)

    if not p_steer.exists():
        val_items = _read_jsonl_gz(data_dir / f"v3_steering_val_120_{tok_key}.jsonl.gz")
        test_items = _read_jsonl_gz(data_dir / f"v3_steering_test_300_{tok_key}.jsonl.gz")
        cand_layers = sorted({int(round(f * n_layers)) for f in (0.45, 0.60, 0.72, 0.80, 0.88) if 0 < int(round(f * n_layers)) < n_layers})
        hs_val = _extract_hidden_logged(model, tok, val_items, cand_layers, batch_size=batch_size, tag="steer_val")
        hs_ct = _extract_hidden_logged(model, tok, ctrl_at, cand_layers, batch_size=batch_size, tag="steer_ct")

        best_layer, best_cv = cand_layers[0], -1.0
        layer_cv = {}
        y_val = np.array([it["c"] for it in val_items], dtype=np.int64)
        for pos, li in enumerate(cand_layers):
            X_v = np.stack([hs_val[it["sample_id"]][pos] for it in val_items], axis=0)
            oof = np.zeros(len(val_items), dtype=np.float64)
            for fold in range(5):
                tr, te = np.arange(len(val_items)) % 5 != fold, np.arange(len(val_items)) % 5 == fold
                pr = fit_ridge_logistic_probe(X_v[tr], y_val[tr], c_reg=1.0)
                oof[te] = predict_ridge_logistic_probe(pr, X_v[te])
            cv_auc = float(auroc_fp64(y_val, oof))
            layer_cv[str(li)] = round(cv_auc, 4)
            if cv_auc > best_cv:
                best_cv, best_layer = cv_auc, li

        bpos = cand_layers.index(best_layer)
        X_fit = np.concatenate([
            np.stack([hs_val[it["sample_id"]][bpos] for it in val_items], axis=0),
            np.stack([hs_ct[it["sample_id"]][bpos] for it in ctrl_at], axis=0),
        ], axis=0)
        y_fit = np.concatenate([y_val, np.zeros(len(ctrl_at), dtype=np.int64)], axis=0)
        probe = fit_ridge_logistic_probe(X_fit, y_fit, c_reg=1.0)
        v_raw = probe["w"] / np.maximum(probe["std"], 1e-6)
        v_hat_np = (v_raw / max(1e-9, float(np.linalg.norm(v_raw)))).astype(np.float32)
        rng = np.random.default_rng(42)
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
            "quant": "nf4",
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
    print(f"[{slug}] NF4 unprefixed fallback COMPLETE in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Track B Colab runner.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/v6_unprefixed"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/v6"))
    parser.add_argument(
        "--stage",
        default="all",
        choices=["controls_and_ml", "qwen14b_p1", "qwen14b_p2", "qwen14b_nf4_unprefixed", "all"],
    )
    parser.add_argument("--qwen14b-batch-size", type=int, default=8)
    args = parser.parse_args()

    if args.stage in ("controls_and_ml", "all"):
        run_controls_and_ml(args.data_dir, args.out_dir)
    if args.stage in ("qwen14b_p1", "all"):
        run_qwen14b_suite(
            args.data_dir,
            args.out_dir / "qwen3_14b_bf16_root",
            quant="bf16",
            batch_size=args.qwen14b_batch_size,
            stages="part1",
        )
    if args.stage in ("qwen14b_p2", "all"):
        run_qwen14b_suite(
            args.data_dir,
            args.out_dir / "qwen3_14b_bf16_root",
            quant="bf16",
            batch_size=args.qwen14b_batch_size,
            stages="part2",
        )
    if args.stage == "qwen14b_nf4_unprefixed":
        run_qwen14b_nf4_unprefixed(args.data_dir, args.out_dir, batch_size=args.qwen14b_batch_size)


if __name__ == "__main__":
    main()
