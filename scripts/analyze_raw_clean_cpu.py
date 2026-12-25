"""CPU-only unconfounded Raw B4 (L/2, L, [L/2, L]) & Ctrl*_ prefix-shortcut audit."""
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.analyze_v3_all import (
    _calibrate_probe_thresholds,
    _fit_probe_moment_stats,
    _read_gz,
    _standardize_probe_scores,
)
from scripts.analyze_v5_breakthrough import (
    V5_MODELS,
    _extract_feature_matrix,
    _load_v5_model_hidden_and_prompts,
    _run_loro_6rel,
    _run_oof80_contrastive,
)
from src.pccp.conformal import predict_abstention
from src.pccp.stats import auroc_fp64


def main() -> None:
    v3_data = Path("data/processed/v3")
    ev_asym = json.loads(Path("outputs/v5/evidence_pair_asymmetry.json").read_text(encoding="utf-8"))
    out: Dict[str, dict] = {"models": {}}

    for slug, label, tok_key in V5_MODELS:
        loaded = _load_v5_model_hidden_and_prompts(slug, tok_key)
        if loaded is None:
            continue
        id_hs, ctrl_hs, ood_hs, core_prompts = loaded
        val_r = [r for r in core_prompts if r["split"] == "val"]
        cal_r = [r for r in core_prompts if r["split"] == "cal"]
        test_r = [r for r in core_prompts if r["split"] == "test"]
        ctrl_at = _read_gz(v3_data / f"v3_control_a_train_{tok_key}.jsonl.gz")
        ctrl_b = _read_gz(v3_data / f"v3_control_b_{tok_key}.jsonl.gz")
        ood1_r = _read_gz(v3_data / f"v3_ood1_{tok_key}.jsonl.gz")
        ood2_r = _read_gz(v3_data / f"v3_ood2_clean_{tok_key}.jsonl.gz")

        # 1. Clean Raw B4 LORO (zero CtrlAT_ data)
        loro_mid = _run_loro_6rel(
            val_r, cal_r, test_r, id_hs, "L_over_2", c_reg=1.0,
            ctrl_at=None, ctrl_ae=None, ctrl_b=None, ctrl_hs=None,
        )["raw_id_mean"]
        loro_last = _run_loro_6rel(
            val_r, cal_r, test_r, id_hs, "L", c_reg=1.0,
            ctrl_at=None, ctrl_ae=None, ctrl_b=None, ctrl_hs=None,
        )["raw_id_mean"]
        loro_multi = _run_loro_6rel(
            val_r, cal_r, test_r, id_hs, "multi_L2_L", c_reg=1.0,
            ctrl_at=None, ctrl_ae=None, ctrl_b=None, ctrl_hs=None,
        )["raw_id_mean"]

        # 2. Clean Raw [L/2, L] ID, OOD-1, Clean OOD-2 (zero CtrlAT_ data)
        cal_raw_m, test_raw_m, _, pred_m = _run_oof80_contrastive(
            cal_r, val_r, test_r, id_hs, "multi_L2_L", c_reg=1.0, seed=42,
            ctrl_at=None, ctrl_hs=None,
        )
        st_m = _fit_probe_moment_stats(cal_r, cal_raw_m, tau0=5.0)
        sc_test_m = _standardize_probe_scores(test_r, test_raw_m, st_m)
        id_auc_m = auroc_fp64(np.array([r["c"] for r in test_r]), np.array([sc_test_m[r["sample_id"]] for r in test_r]))
        ood1_auc_m = auroc_fp64(
            np.array([r["c"] for r in ood1_r]),
            pred_m(_extract_feature_matrix(ood_hs, ood1_r, "multi_L2_L")),
        )
        ood2_auc_m = auroc_fp64(
            np.array([r["c"] for r in ood2_r]),
            pred_m(_extract_feature_matrix(ood_hs, ood2_r, "multi_L2_L")),
        )

        # 3. Causal Ctrl*_ Prefix-Shortcut Audit on Layer L (Raw vs Contrastive)
        cal_raw_r, _, _, pred_raw_L = _run_oof80_contrastive(
            cal_r, val_r, test_r, id_hs, "L", c_reg=1.0, seed=42,
            ctrl_at=None, ctrl_hs=None,
        )
        st_raw_L = _fit_probe_moment_stats(cal_r, cal_raw_r, tau0=5.0)
        thrs_raw_L = _calibrate_probe_thresholds(cal_r, _standardize_probe_scores(cal_r, cal_raw_r, st_raw_L), alpha=0.05, gamma=0.0)

        cal_con_r, _, _, pred_con_L = _run_oof80_contrastive(
            cal_r, val_r, test_r, id_hs, "L", c_reg=1.0, seed=42,
            ctrl_at=ctrl_at, ctrl_hs=ctrl_hs,
        )
        st_con_L = _fit_probe_moment_stats(cal_r, cal_con_r, tau0=5.0)
        thrs_con_L = _calibrate_probe_thresholds(cal_r, _standardize_probe_scores(cal_r, cal_con_r, st_con_L), alpha=0.05, gamma=0.0)

        ood2_c1 = [r for r in ood2_r if r["c"] == 1]
        X_o2_c1 = _extract_feature_matrix(ood_hs, ood2_c1, "L")
        sc_o2_raw = _standardize_probe_scores(ood2_c1, pred_raw_L(X_o2_c1), st_raw_L)
        sc_o2_con = _standardize_probe_scores(ood2_c1, pred_con_L(X_o2_c1), st_con_L)
        dz_ood2 = float(np.mean([sc_o2_con[r["sample_id"]] for r in ood2_c1]) - np.mean([sc_o2_raw[r["sample_id"]] for r in ood2_c1]))

        cb_c1 = [r for r in ctrl_b if r["c"] == 1]
        X_cb_c1 = _extract_feature_matrix(ctrl_hs, cb_c1, "L")
        sc_cb_raw = _standardize_probe_scores(cb_c1, pred_raw_L(X_cb_c1), st_raw_L)
        sc_cb_con = _standardize_probe_scores(cb_c1, pred_con_L(X_cb_c1), st_con_L)
        dz_ctrlb = float(np.mean([sc_cb_con[r["sample_id"]] for r in cb_c1]) - np.mean([sc_cb_raw[r["sample_id"]] for r in cb_c1]))
        cbr_cb_raw = 1.0 - sum(predict_abstention(sc_cb_raw[r["sample_id"]], float(thrs_raw_L[r["Lq"]])) for r in cb_c1) / len(cb_c1)
        cbr_cb_con = 1.0 - sum(predict_abstention(sc_cb_con[r["sample_id"]], float(thrs_con_L[r["Lq"]])) for r in cb_c1) / len(cb_c1)

        ea = ev_asym[slug]
        out["models"][slug] = {
            "label": label,
            "lq_match_pct": round(ea["prompt_lang_match_share_of_single_val"] * 100.0, 1),
            "val_b_pct": round(ea["val_b_share_of_single_val"] * 100.0, 1),
            "raw_loro_L2": loro_mid,
            "raw_loro_L": loro_last,
            "raw_loro_multi": loro_multi,
            "raw_multi_id_auc": round(float(id_auc_m), 4),
            "raw_multi_ood1_auc": round(float(ood1_auc_m), 4),
            "raw_multi_ood2_auc": round(float(ood2_auc_m), 4),
            "ctrl_audit": {
                "ood2_c1_delta_z": round(dz_ood2, 2),
                "ctrlb_c1_delta_z": round(dz_ctrlb, 2),
                "ctrlb_c1_cbr_raw_pct": round(cbr_cb_raw * 100.0, 1),
                "ctrlb_c1_cbr_con_pct": round(cbr_cb_con * 100.0, 1),
            },
        }
        print(
            f"{slug:20s} | Lq={out['models'][slug]['lq_match_pct']:4.1f}% | "
            f"RawLORO L/2={loro_mid:.4f} L={loro_last:.4f} [L/2,L]={loro_multi:.4f} | "
            f"OOD2={ood2_auc_m:.4f} | CtrlB dz={dz_ctrlb:+.2f} CBR:{cbr_cb_raw*100:.1f}%->{cbr_cb_con*100:.1f}%"
        )

    out_path = Path("outputs/v5/raw_clean_cpu_summary.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
