# PCCP: Cross-Lingual Conflict Representations, Decoding-Stage Suppression, and Language-Conditional Conformal Abstention

Official codebase, zero-leakage multilingual datasets, verified experimental artifacts, and 8-page ACL-formatted working preprint ([`paper_v4/main.pdf`](paper_v4/main.pdf)) for **Parity-Controlled Conformal Conflict Abstention (PCCP)**.

![PCCP Overview Pipeline](paper_v4/figures/fig0_overview.png)

## Headline Results (Unconfounded, Zero `Ctrl*_` Data)

Evaluated across **7 open-weight models (3B–14B)**, **6 languages** (`eng`, `swe`, `deu`, `rus`, `tur`, `cmn`), and **6 localized relations** under $\le 5$-token context parity and $0\%$ entity overlap:

| Model | Surface $c=1$ | $L_q$ Match (`VAL_B`) | Raw $B_4$ ID CV | Raw `[L/2, L]` LORO | Raw `[L/2, L]` Clean OOD-2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B` | 22.22% | 81.3% (64.2%) | 0.9930 | 0.9657 | 0.8163 |
| `Qwen3-8B` | 1.85% | 79.2% (55.8%) | 0.9941 | 0.9774 | 0.8355 |
| `Qwen3-14B (NF4)` | 26.94% | 66.3% (70.0%) | 0.9998 | 0.9977 | 0.9260 |
| `DS-R1-Llama-8B` | 0.93% | 63.1% (70.3%) | 0.9340 | 0.9499 | 0.7862 |
| `Gemma-3-4B-IT` | 2.22% | 51.8% (66.1%) | 0.9911 | 0.9615 | 0.7331 |
| `Llama-3.2-3B-Inst.` | 5.37% | 78.2% (56.8%) | 0.9839 | 0.9137 | 0.7718 |
| `Ministral-8B-Inst.` | 0.00% | 83.0% (53.0%) | 0.9867 | 0.9799 | 0.8369 |

## Installation (Linux & macOS)

```bash
git clone https://github.com/danglinhphan/PCCP.git
cd PCCP
pip install -e .                 # Core toolkit (NumPy/SciPy, Linux & macOS)
pip install -e ".[plot,dev]"     # Optional: matplotlib figure scripts + pytest
pip install -e ".[macos]"        # Optional: Apple Silicon MLX backend
```

## Toolkit Quickstart (`src/pccp/toolkit.py`)

```python
from pccp.toolkit import MultiDepthContrastiveProbe, AdaptiveShrinkageConformal

# 1. Fit joint [L/2, L] logit-space probe on prefill hidden states
probe = MultiDepthContrastiveProbe(C=1.0).fit(h_mid_train, h_last_train, y_train)
scores_cal = probe.decision_function(h_mid_cal, h_last_cal)

# 2. Calibrate per-language finite-sample conformal abstention thresholds
conformal = AdaptiveShrinkageConformal(alpha=0.05).fit(scores_by_lang)
abstain = conformal.should_abstain(score=probe.decision_function(h_mid_q, h_last_q)[0], lang="swe_Latn")
```

## Reproducibility & Verification

Reproducibility is organized into three tiers depending on available artifacts and hardware:

### Tier 1: Fresh-Clone Offline Verification (Git-Tracked Files Only)
Runs purely from git-tracked datasets, archived summaries, and source code without GPU or gitignored hidden-state archives:
```bash
# Run offline unit, V3 zero-overlap integrity, and V4/V5 pipeline tests
.venv/bin/pytest -q

# Recompute evidence-pair asymmetry, classifier kappa audit, canonical paper metrics, LaTeX checks, and figures
python scripts/analyze_evidence_pairs.py
python scripts/score_classifier_kappa.py
python scripts/build_v4_paper_metrics.py
python scripts/verify_v4_latex_numbers.py
uv run --with matplotlib python scripts/plot_v4_figures.py
uv run --with matplotlib python scripts/plot_overview_figure.py
```

### Tier 2: Full Local CPU Core (Requires Gitignored Core Artifacts)
Requires the gitignored core prompt files (`data/processed/pccp_v2_*.jsonl.gz`) and BF16 hidden-state archives (`outputs/v2_colab_*_bf16_hidden_core.npz`) on disk:
```bash
python scripts/analyze_raw_clean_cpu.py
python scripts/analyze_v4_all.py --out-dir outputs/v4
python scripts/analyze_v5_breakthrough.py
```

### Tier 3: CUDA GPU & Apple Silicon MLX Runners
Full model inference, prefill hidden-state extraction, activation steering, and 4-bit quantization audits:
```bash
python scripts/run_v3_colab_suite.py
python scripts/run_v4_colab_suite.py
python scripts/run_v5_qwen14b_colab.py
python scripts/run_local_mlx_pilot.py
```

## Repository Layout

- `src/pccp/` — `toolkit.py` (`MultiDepthContrastiveProbe`, `AdaptiveShrinkageConformal`), `conformal.py` (Proposition 1 / Theorem 1), `stats.py`, `parity_builder.py`, `prepare.py`
- `data/processed/v3/` — Zero-overlap `OOD-1`, `Clean OOD-2`, `Control A/B`, and `steering` splits
- `data/processed/v6_unprefixed/` — Unprefixed Control A/B splits (`--unprefixed-controls`) ready for Track B GPU re-extraction
- `scripts/` — CPU analysis (`analyze_raw_clean_cpu.py`, `analyze_evidence_pairs.py`, `verify_v4_latex_numbers.py`), figure generation (`plot_overview_figure.py`, `plot_v4_figures.py`), and Colab GPU runners (`run_v6_trackb_colab.py`)
- `docs/external_annotation_protocol.md` & `scripts/score_heldout_audit.py` — External blind annotation protocol & multi-annotator $\kappa$ scorer for `outputs/v5/heldout_audit_blind.jsonl` (`N=180`)
- `paper_v4/` — 8-page ACL Main working preprint (`main.tex`, `main.pdf`, `figures/`, `generated_tables/`)
- `tests/` — 46 unit, zero-overlap integrity, and LaTeX consistency tests

## Known Audit Note (Control A/B Entity-Prefix Confound)
An independent audit identified that `v3_control_a_*` and `v3_control_b_*` contain literal `CtrlAT_`, `CtrlAE_`, and `CtrlB_` entity prefixes in the prompt text (`scripts/build_v3_datasets.py`), which confounds `Contrastive B4` Control A false-positive claims (causing `-1.76` to `-4.77σ` logit collapse on `CtrlB c=1`, pending unprefixed GPU prefill re-extraction). All `Raw B4` evaluations, `Raw [L/2, L]` LORO & Clean OOD-2 results, causal interventions (`<think>` and steering), prompt-language selection asymmetry, and conformal shrinkage theory (Proposition 1 / Theorem 1) are unaffected.
