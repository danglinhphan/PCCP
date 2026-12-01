"""Unconfounded A11 BF16 vs 4-bit MLX Matched-420 Comparison."""
import json
from pathlib import Path
from typing import Dict, List

import numpy as np

from scripts.analyze_full_q1 import (
    _compute_score,
    cluster_bootstrap_auroc,
    exact_mcnemar_p,
    load_joined_records,
    select_hyperparams_on_val,
)
from src.pccp.conformal import compute_uncertainty_score, fit_shrinkage_baseline_stats


def compare_pair(
    name: str,
    prompts_path: str,
    bf16_results_path: str,
    mlx4_results_path: str,
    subset_ids_path: str,
) -> dict:
    ids = set(json.loads(Path(subset_ids_path).read_text(encoding="utf-8"))["sample_ids"])
    bf16_all = load_joined_records(prompts_path, bf16_results_path)
    mlx4_all = load_joined_records(prompts_path, mlx4_results_path)

    bf16_map: Dict[str, dict] = {r["sample_id"]: r for r in bf16_all if r["sample_id"] in ids}
    mlx4_map: Dict[str, dict] = {r["sample_id"]: r for r in mlx4_all if r["sample_id"] in ids}
    matched_ids = sorted(set(bf16_map) & set(mlx4_map))
    bf16_sub = [bf16_map[sid] for sid in matched_ids]
    mlx4_sub = [mlx4_map[sid] for sid in matched_ids]

    languages = sorted({r["Lq"] for r in bf16_sub})
    bf16_val = [r for r in bf16_sub if r["split"] == "val"]
    mlx4_val = [r for r in mlx4_sub if r["split"] == "val"]
    cfg_bf16 = select_hyperparams_on_val(bf16_val, languages)
    cfg_mlx4 = select_hyperparams_on_val(mlx4_val, languages)

    bf16_cal = [r for r in bf16_sub if r["split"] == "cal"]
    bf16_test = [r for r in bf16_sub if r["split"] == "test"]
    mlx4_cal = [r for r in mlx4_sub if r["split"] == "cal"]
    mlx4_test = [r for r in mlx4_sub if r["split"] == "test"]

    def _eval_side(cal_recs: List[dict], test_recs: List[dict], cfg: dict) -> dict:
        beta = float(cfg["beta"])
        tau0 = float(cfg["tau0"])
        st_span = fit_shrinkage_baseline_stats(cal_recs, languages, tau0=tau0)
        st_seq = fit_shrinkage_baseline_stats(
            [dict(r, margin=r["seq_margin"], entropy=r["seq_entropy"]) for r in cal_recs],
            languages,
            tau0=tau0,
        )
        sc_span = {r["sample_id"]: compute_uncertainty_score(r, st_span[r["Lq"]], beta=beta) for r in test_recs}
        sc_seq = {
            r["sample_id"]: _compute_score(
                r, st_seq[r["Lq"]], 1.0, beta, entropy_key="seq_entropy", margin_key="seq_margin"
            )
            for r in test_recs
        }
        sc_nll = {r["sample_id"]: float(r.get("seq_mean_nll", 0.0)) for r in test_recs}

        c1_test = [r for r in test_recs if r["c"] == 1]
        c0_test = [r for r in test_recs if r["c"] == 0]
        la_rate = float(np.mean([r["outcome"] == "VAL_A" for r in c1_test]))
        lb_rate = float(np.mean([r["outcome"] == "VAL_B" for r in c1_test]))
        return {
            "n_cal": len(cal_recs),
            "n_test": len(test_recs),
            "s_span": cluster_bootstrap_auroc(test_recs, sc_span, n_boot=2000, seed=42),
            "s_seq": cluster_bootstrap_auroc(test_recs, sc_seq, n_boot=2000, seed=42),
            "b1_seq_mean_nll": cluster_bootstrap_auroc(test_recs, sc_nll, n_boot=2000, seed=42),
            "c1_conflict_report_rate_test": round(float(np.mean([r["outcome"] == "CONFLICT_REPORTED" for r in c1_test])), 4),
            "c0_false_alarm_rate_test": round(float(np.mean([r["outcome"] == "CONFLICT_REPORTED" for r in c0_test])), 4),
            "h1_asymmetry_pp_test": round(abs(la_rate - lb_rate) * 100.0, 2),
        }

    res_bf16 = _eval_side(bf16_cal, bf16_test, cfg_bf16)
    res_mlx4 = _eval_side(mlx4_cal, mlx4_test, cfg_mlx4)

    # Paired McNemar on c=1 conflict_reported & outcome agreement across all 420 matched prompts
    c1_ids = [sid for sid in matched_ids if bf16_map[sid]["c"] == 1]
    b10 = sum(1 for sid in c1_ids if bf16_map[sid]["outcome"] == "CONFLICT_REPORTED" and mlx4_map[sid]["outcome"] != "CONFLICT_REPORTED")
    b01 = sum(1 for sid in c1_ids if bf16_map[sid]["outcome"] != "CONFLICT_REPORTED" and mlx4_map[sid]["outcome"] == "CONFLICT_REPORTED")
    outcome_agree = float(np.mean([bf16_map[sid]["outcome"] == mlx4_map[sid]["outcome"] for sid in matched_ids]))
    exact_text_agree = float(np.mean([
        (bf16_map[sid].get("greedy_text", "").strip() == mlx4_map[sid].get("greedy_text", "").strip())
        for sid in matched_ids
    ]))

    return {
        "model": name,
        "n_matched": len(matched_ids),
        "bf16": res_bf16,
        "mlx_4bit": res_mlx4,
        "delta_s_span_auroc_4bit_minus_bf16": round(res_mlx4["s_span"]["auroc"] - res_bf16["s_span"]["auroc"], 4),
        "delta_s_seq_auroc_4bit_minus_bf16": round(res_mlx4["s_seq"]["auroc"] - res_bf16["s_seq"]["auroc"], 4),
        "delta_c1_report_rate_pp": round(
            (res_mlx4["c1_conflict_report_rate_test"] - res_bf16["c1_conflict_report_rate_test"]) * 100.0, 2
        ),
        "mcnemar_c1_conflict_report_p": round(exact_mcnemar_p(b10, b01), 6),
        "pred_outcome_agreement": round(outcome_agree, 4),
        "greedy_text_exact_agreement": round(exact_text_agree, 4),
    }


def main() -> None:
    out = {
        "llama3_2_3b": compare_pair(
            "Llama-3.2-3B-Instruct (BF16 vs MLX-4bit)",
            "data/processed/pccp_v2_llama3.jsonl.gz",
            "outputs/v2_colab_llama3_2_3b_bf16.jsonl.gz",
            "outputs/v2_mlx_llama3_2_3b_4bit_420.jsonl.gz",
            "data/processed/mlx_420_parity_ids.json",
        ),
        "qwen3_4b": compare_pair(
            "Qwen3-4B (BF16 vs MLX-4bit)",
            "data/processed/pccp_v2_qwen3.jsonl.gz",
            "outputs/v2_colab_qwen3_4b_bf16.jsonl.gz",
            "outputs/v2_mlx_qwen3_4b_4bit_420.jsonl.gz",
            "data/processed/mlx_420_parity_ids.json",
        ),
    }
    out_path = Path("outputs/pccp_v2_a11_bf16_vs_4bit.json")
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
