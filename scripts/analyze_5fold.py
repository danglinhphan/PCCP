"""5-seed Entity-Disjoint Split Evaluation on Real Exp 2 Logs (CPU float64)."""
import json
from pathlib import Path
import numpy as np
from src.pccp.conformal import (
    fit_per_language_baseline_stats,
    compute_uncertainty_score,
    calibrate_mondrian_thresholds,
    calibrate_global_threshold,
    predict_abstention,
)
from src.pccp.stats import auroc_fp64


def main() -> None:
    prompts = {json.loads(l)["sample_id"]: json.loads(l) for l in open("data/processed/pilot_prompts.jsonl") if l.strip()}
    records = []
    for line in open("outputs/mlx_llama3_2_3b_4bit_aligned.jsonl"):
        if not line.strip():
            continue
        res = json.loads(line)
        p = prompts[res["sample_id"]]
        records.append({
            "sample_id": res["sample_id"],
            "entity_id": p["entity_id"],
            "Lq": p["Lq"],
            "c": p["c"],
            "margin": float(res["margin_top2"]),
            "entropy": float(res["entropy_top50"]),
        })

    entities = sorted({r["entity_id"] for r in records})
    languages = sorted({r["Lq"] for r in records})
    rng = np.random.default_rng(42)

    aurocs, glob_worst, ms_worst, glob_cov, ms_cov = [], [], [], [], []
    for seed in [42, 101, 202, 303, 404]:
        perm = np.random.default_rng(seed).permutation(entities)
        cal_ents = set(perm[:4])  # 4 entities for cal (~192 samples), 2 for test (~96 samples)
        cal_rec = [r for r in records if r["entity_id"] in cal_ents]
        test_rec = [r for r in records if r["entity_id"] not in cal_ents]

        stats_L = fit_per_language_baseline_stats(cal_rec, languages)
        for r in records:
            r["S"] = compute_uncertainty_score(r, stats_L[r["Lq"]], beta=0.5)

        aurocs.append(auroc_fp64(np.array([r["c"] for r in test_rec]), np.array([r["S"] for r in test_rec])))
        thr_m = calibrate_mondrian_thresholds(cal_rec, stats_L, languages, beta=0.5, alpha=0.10)
        thr_g = calibrate_global_threshold(cal_rec, stats_L, beta=0.5, alpha=0.10)

        for per_lang, w_list, c_list in [(False, glob_worst, glob_cov), (True, ms_worst, ms_cov)]:
            cbrs = []
            for L in languages:
                c1_L = [r for r in test_rec if r["c"] == 1 and r["Lq"] == L]
                if c1_L:
                    misses = sum(1 - predict_abstention(r["S"], thr_m[L] if per_lang else thr_g) for r in c1_L)
                    cbrs.append(misses / len(c1_L))
            w_list.append(max(cbrs))
            c0 = [r for r in test_rec if r["c"] == 0]
            c_list.append(sum(1 - predict_abstention(r["S"], thr_m[r["Lq"]] if per_lang else thr_g) for r in c0) / len(c0))

    out = {
        "n_splits": 5,
        "auroc_mean": round(float(np.mean(aurocs)), 4),
        "auroc_sd": round(float(np.std(aurocs, ddof=1)), 4),
        "global_crc_worst_cbr_mean": round(float(np.mean(glob_worst)), 4),
        "global_crc_cov_mean": round(float(np.mean(glob_cov)), 4),
        "ms_cca_worst_cbr_mean": round(float(np.mean(ms_worst)), 4),
        "ms_cca_cov_mean": round(float(np.mean(ms_cov)), 4),
    }
    Path("outputs/pccp_5fold_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
