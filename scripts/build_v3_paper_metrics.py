"""Stage 5: Consolidate all validated V2 ID caches + V3 experimental JSONs into outputs/v3/paper_metrics.json."""
import json
import os
from pathlib import Path
from typing import Any, Dict

MODELS = [
    ("qwen3_4b", "Qwen3-4B", "Qwen34B"),
    ("qwen3_8b", "Qwen3-8B", "Qwen38B"),
    ("gemma3_4b", "Gemma-3-4B-IT", "Gemma34B"),
    ("llama3_2_3b", "Llama-3.2-3B-Instruct", "Llama323B"),
    ("ministral_8b", "Ministral-8B-Instruct-2410", "Ministral8B"),
]


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    out_dir = Path("outputs/v3")
    repo_audit = json.loads((out_dir / "repo_audit.json").read_text())
    decision_log = json.loads((out_dir / "decision_log.json").read_text())
    stage1 = json.loads((out_dir / "stage1_controls_summary.json").read_text())
    stage2 = json.loads((out_dir / "stage2_ood_summary.json").read_text())
    stage3 = json.loads((out_dir / "stage3_causal_summary.json").read_text())
    stage4 = json.loads((out_dir / "stage4_multiseed_w1.json").read_text())

    fertility = json.loads(Path("outputs/token_fertility_audit.json").read_text())
    a11 = json.loads(Path("outputs/pccp_v2_a11_bf16_vs_4bit.json").read_text())

    v2_models: Dict[str, Any] = {}
    for slug, _, _ in MODELS:
        v2_models[slug] = json.loads(Path(f"outputs/pccp_v2_{slug}_bf16.json").read_text())

    metrics = {
        "repo_audit": repo_audit,
        "decision_log": decision_log,
        "token_fertility": fertility,
        "v2_id_summary": {
            slug: {
                "greedy_truncation_audit": v2_models[slug]["greedy_truncation_audit"],
                "matched_factorial_h1": v2_models[slug]["matched_factorial_h1"],
                "wrapper_ablation_a10": v2_models[slug]["wrapper_ablation_a10"],
                "sota_uq_baselines": v2_models[slug]["sota_uq_baselines"],
                "pccp_hidden_conformal": v2_models[slug]["pccp_hidden_conformal"],
                "canonical_heldout_eval": v2_models[slug]["canonical_heldout_eval"],
                "exchangeable_unit_eval": v2_models[slug]["exchangeable_unit_eval"],
                "small_n_learning_curve": v2_models[slug]["small_n_learning_curve"],
                "ablation_matrix_6_plus_1": v2_models[slug]["ablation_matrix_6_plus_1"],
            }
            for slug, _, _ in MODELS
        },
        "a11_quantization": a11,
        "stage1_controls": stage1,
        "stage2_ood": stage2,
        "stage3_causal": stage3,
        "stage4_multiseed_w1": stage4,
    }
    _atomic_write_json(out_dir / "paper_metrics.json", metrics)
    print(f"Wrote canonical source of truth -> {out_dir / 'paper_metrics.json'}")


if __name__ == "__main__":
    main()
