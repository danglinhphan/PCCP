"""Stage V4-3: Consolidate all verified V2/V3 + V4 experimental JSONs into outputs/v4/paper_metrics.json."""
import json
import os
from pathlib import Path
from typing import Any, Dict

V2_MODELS = ["qwen3_4b", "qwen3_8b", "gemma3_4b", "llama3_2_3b", "ministral_8b"]


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    v4_dir = Path("outputs/v4")
    v3_dir = Path("outputs/v3")

    repo_audit = json.loads((v3_dir / "repo_audit.json").read_text())
    fertility = json.loads(Path("outputs/token_fertility_audit.json").read_text())
    a11 = json.loads(Path("outputs/pccp_v2_a11_bf16_vs_4bit.json").read_text())
    s4_v3 = json.loads((v3_dir / "stage4_multiseed_w1.json").read_text())
    s1_v3 = json.loads((v3_dir / "stage1_controls_summary.json").read_text())

    v4_headline = json.loads((v4_dir / "v4_headline.json").read_text())
    v4_controls = json.loads((v4_dir / "v4_controls_loro_b3.json").read_text())
    v4_ood = json.loads((v4_dir / "v4_ood_fewshot.json").read_text())
    v4_per_lang = json.loads((v4_dir / "v4_per_language.json").read_text())
    v4_small_n = json.loads((v4_dir / "v4_small_n_dual.json").read_text())
    v4_causal = json.loads((v4_dir / "v4_causal.json").read_text())
    v4_kappa = json.loads((v4_dir / "classifier_kappa_audit.json").read_text())

    v5_dir = Path("outputs/v5")
    v5_multidepth = json.loads((v5_dir / "v5_multidepth_probe.json").read_text()) if (v5_dir / "v5_multidepth_probe.json").exists() else {}
    v5_ood2_adapt = json.loads((v5_dir / "v5_ood2_adaptation.json").read_text()) if (v5_dir / "v5_ood2_adaptation.json").exists() else {}

    v2_id_summary: Dict[str, Any] = {}
    for slug in V2_MODELS:
        v2m = json.loads(Path(f"outputs/pccp_v2_{slug}_bf16.json").read_text())
        v2_id_summary[slug] = {
            "greedy_truncation_audit": v2m["greedy_truncation_audit"],
            "matched_factorial_h1": v2m["matched_factorial_h1"],
            "wrapper_ablation_a10": v2m["wrapper_ablation_a10"],
            "sota_uq_baselines": v2m["sota_uq_baselines"],
            "exchangeable_unit_eval": v2m["exchangeable_unit_eval"],
        }

    metrics = {
        "repo_audit": repo_audit,
        "token_fertility": fertility,
        "a11_quantization": a11,
        "w1_vs_uniform_audit": s4_v3["w1_vs_uniform_audit"],
        "v2_id_summary": v2_id_summary,
        "v3_raw_controls_ref": s1_v3,
        "v4_headline": v4_headline,
        "v4_controls_loro_b3": v4_controls,
        "v4_ood_fewshot": v4_ood,
        "v4_per_language": v4_per_lang,
        "v4_small_n_dual": v4_small_n,
        "v4_causal": v4_causal,
        "v4_classifier_kappa": v4_kappa,
        "v5_multidepth": v5_multidepth,
        "v5_ood2_adaptation": v5_ood2_adapt,
    }
    _atomic_write_json(v4_dir / "paper_metrics.json", metrics)
    _atomic_write_json(v5_dir / "paper_metrics.json", metrics)
    print(f"Wrote canonical V4+V5 metrics -> {v4_dir / 'paper_metrics.json'} & {v5_dir / 'paper_metrics.json'}")


if __name__ == "__main__":
    main()
