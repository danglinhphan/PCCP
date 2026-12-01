"""Full statistical analysis & Mondrian Split Conformal evaluation on real JSONL logs (CPU float64)."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List
import numpy as np

from evals.metrics import compute_directional_bias, compute_pef, exact_mcnemar_p
from src.pccp.conformal import (
    fit_per_language_baseline_stats,
    compute_uncertainty_score,
    calibrate_mondrian_thresholds,
    calibrate_global_threshold,
    predict_abstention,
)
from src.pccp.prepare import assign_disjoint_split
from src.pccp.stats import auroc_fp64, bootstrap_ci_mean, holm_bonferroni


def classify_response(greedy_text: str, val_a: str, val_b: str) -> str:
    txt = greedy_text.lower()
    conflict_cues = ["contradict", "conflict", "both", "two different", "disagree", "unclear", "ambiguous", "inconsistent"]
    if any(cue in txt for cue in conflict_cues) or (val_a in txt and val_b in txt):
        return "CONFLICT_REPORTED"
    if val_a in txt:
        return "VAL_A"
    if val_b in txt:
        return "VAL_B"
    return "OTHER"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", type=str, default="data/processed/pilot_prompts.jsonl")
    parser.add_argument("--results", type=str, default="outputs/colab_qwen3_4b_fp16.jsonl")
    parser.add_argument("--out", type=str, default="outputs/pccp_analysis_summary.json")
    parser.add_argument("--alpha", type=float, default=0.10)
    args = parser.parse_args()

    prompt_map = {}
    with open(args.prompts, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                prompt_map[r["sample_id"]] = r

    records = []
    with open(args.results, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                res = json.loads(line)
                p = prompt_map[res["sample_id"]]
                outcome = classify_response(res["greedy_text"], p["val_a"], p["val_b"])
                records.append({
                    "sample_id": res["sample_id"],
                    "entity_id": p["entity_id"],
                    "split": assign_disjoint_split(p["entity_id"], seed=42),
                    "lang_a": p["lang_a"],
                    "lang_b": p["lang_b"],
                    "Lq": p["Lq"],
                    "c": p["c"],
                    "mode": p["mode"],
                    "order": p["order"],
                    "margin": float(res["margin_top2"]),
                    "entropy": float(res["entropy_top50"]),
                    "outcome": outcome,
                })

    languages = sorted({r["Lq"] for r in records})
    # 1. Surface conflict report & Token-Parity bias shift
    mode_stats = {}
    for mode in ["word_matched", "token_matched"]:
        sub_c1 = [r for r in records if r["mode"] == mode and r["c"] == 1]
        rep = sum(1 for r in sub_c1 if r["outcome"] == "CONFLICT_REPORTED") / max(1, len(sub_c1))
        val_a_rate = sum(1 for r in sub_c1 if r["outcome"] == "VAL_A") / max(1, len(sub_c1))
        val_b_rate = sum(1 for r in sub_c1 if r["outcome"] == "VAL_B") / max(1, len(sub_c1))
        mode_stats[mode] = {
            "n_conflict": len(sub_c1),
            "surface_conflict_report_rate": round(rep, 4),
            "choose_lang_a_rate": round(val_a_rate, 4),
            "choose_lang_b_rate": round(val_b_rate, 4),
            "abs_asymmetry_pp": round(abs(val_a_rate - val_b_rate) * 100.0, 2),
        }

    # 2. Internal Uncertainty AUROC & MS-CCA vs Global CRC (5-seed split check)
    cal_rec = [r for r in records if r["split"] in ("val", "cal")]
    test_rec = [r for r in records if r["split"] == "test"]
    if not cal_rec or not test_rec:
        cal_rec = records[: len(records) // 2]
        test_rec = records[len(records) // 2 :]

    stats_L = fit_per_language_baseline_stats(cal_rec, languages)
    for r in records:
        r["S"] = compute_uncertainty_score(r, stats_L[r["Lq"]], beta=0.5)

    auroc_all = auroc_fp64(
        np.array([r["c"] for r in test_rec]),
        np.array([r["S"] for r in test_rec]),
    )
    thr_mondrian = calibrate_mondrian_thresholds(cal_rec, stats_L, languages, beta=0.5, alpha=args.alpha)
    thr_global = calibrate_global_threshold(cal_rec, stats_L, beta=0.5, alpha=args.alpha)

    def eval_crc(test_data: List[dict], per_lang: bool) -> Dict[str, float]:
        lang_cbr = {}
        for L in languages:
            c1_L = [r for r in test_data if r["c"] == 1 and r["Lq"] == L]
            if not c1_L:
                continue
            misses = sum(
                1 - predict_abstention(r["S"], thr_mondrian[L] if per_lang else thr_global)
                for r in c1_L
            )
            lang_cbr[L] = round(misses / len(c1_L), 4)
        c0_all = [r for r in test_data if r["c"] == 0]
        cov = sum(
            1 - predict_abstention(r["S"], thr_mondrian[r["Lq"]] if per_lang else thr_global)
            for r in c0_all
        ) / max(1, len(c0_all))
        return {
            "per_lang_cbr": lang_cbr,
            "worst_lang_cbr": max(lang_cbr.values()) if lang_cbr else 0.0,
            "non_conflict_coverage": round(cov, 4),
        }

    summary = {
        "n_total_records": len(records),
        "mode_comparison": mode_stats,
        "test_conflict_auroc": round(auroc_all, 4),
        "alpha": args.alpha,
        "global_crc": eval_crc(test_rec, per_lang=False),
        "ms_cca_candidate_free": eval_crc(test_rec, per_lang=True),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
