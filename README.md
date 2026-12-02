# PCCP: Cross-Lingual Conflict Representations, Decoding-Stage Suppression, and Language-Conditional Conformal Abstention

Official codebase, zero-leakage multilingual datasets, verified V2–V5 experimental artifacts, and compiled Q1 manuscript ([`paper_v4/main.pdf`](paper_v4/main.pdf)) for **Parity-Controlled Conformal Conflict Abstention (PCCP)**.

## Key Components (V5 Release)

- **Models Evaluated (7 Open-Weight Models across 5 Architecture/Reasoning Regimes, 3B–14B):**
  - **BF16 (3B–8B):** `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`, `unsloth/gemma-3-4b-it`, `unsloth/Llama-3.2-3B-Instruct`, `mistralai/Ministral-8B-Instruct-2410`
  - **4-bit NF4 Intra-Family Scale Check (compute BF16):** `Qwen/Qwen3-14B`
- **Languages (6):** `eng_Latn`, `swe_Latn`, `deu_Latn`, `rus_Cyrl`, `tur_Latn`, `cmn_Hans`.
- **Zero-Leakage Datasets (`data/processed/v3/`):**
  - Core ID (`N=2,280` per tokenizer + factorial `fac` + `long_ctx` + `wrapper_ablation`) from FLORES+ `devtest`.
  - `OOD-1` (`N=360`): Multilingual Wikinews (CC-BY 2.5/4.0).
  - `Clean OOD-2` (`N=240`): Real-entity historical facts from FLORES+ `dev [0,350)` (0% `devtest` overlap).
  - `Control A` (`non_conflict_distinct`, `N=300` eval + `N=120` contrastive train): Compatible distinct-value relations (`FLORES+ dev [350,750)`).
  - `Control B` (`paraphrase_consistent` vs. `true_conflict`, `N=300`, `FLORES+ dev [750,997)`).
- **V4/V5 Analysis, Adaptation & Verification (`scripts/` & `outputs/v4/`, `outputs/v5/`):**
  - `scripts/run_v5_qwen14b_colab.py` & `scripts/run_v4_colab_suite.py`: $B_3$ `P(Conflict)` stress tests, single/multi-layer steering (`0.5L..0.85L`) with matched random orthogonal controls (`ML-Orth`), DeepSeek-R1-Llama-8B (BF16), and Qwen3-14B (NF4).
  - `scripts/analyze_v4_all.py`: Matched logit-space Raw vs. Contrastive $B_4$ (`OOF-80` + strict `(A1)` `valfit 40+40`), 6-relation LORO, $B_3$ stress tests, Few-Shot Adaptive Shrinkage MS-CCA, 6-language breakdowns, and `<think>` closed-trace dual-value audits.
  - `scripts/analyze_v5_breakthrough.py`: Joint Multi-Depth `[L/2, L]` Contrastive Probe (resolving the $L/2$-vs.-$L$ architectural asymmetry across all 7 models) and Global Entity-Disjoint Clean OOD-2 Few-Shot L2-Anchored Head Adaptation (`XFit` + `5+5 Split`, $\lambda_{\text{anc}}=100$ frozen on OOD-1).
  - `src/pccp/toolkit.py`: Core NumPy/SciPy implementation of `MultiDepthContrastiveProbe` (joint `[L/2, L]` standardized logit-space L2 probe) and `AdaptiveShrinkageConformal` (finite-sample language-conditional abstention).
  - `scripts/build_v4_paper_metrics.py`, `scripts/verify_v4_latex_numbers.py`, `scripts/plot_v4_figures.py`: Canonical JSON consolidation (`v4` & `v5` parity), 219 auto-generated LaTeX macros, 9 data tables, 5 STIX TrueType vector figures, and `tests/test_v4_v5_pipeline.py`.

## Reproducibility & Verification

### Offline Verification on a Fresh Clone
```bash
# Run offline unit, V3 zero-overlap integrity, and V4/V5 pipeline tests (37 passed)
.venv/bin/pytest -q

# Recompute evidence-pair asymmetry, consolidate canonical metrics, verify macros/tables, and plot figures
.venv/bin/python scripts/analyze_evidence_pairs.py
.venv/bin/python scripts/build_v4_paper_metrics.py
.venv/bin/python scripts/verify_v4_latex_numbers.py
uv run --with matplotlib python scripts/plot_v4_figures.py
```

### Full Hidden-State Recomputation (Requires Gitignored Core Artifacts)
`scripts/analyze_v4_all.py` and `scripts/analyze_v5_breakthrough.py` additionally require the gitignored core prompt files (`data/processed/pccp_v2_*.jsonl.gz`) and BF16 hidden-state archives (`outputs/v2_colab_*_bf16_hidden_core.npz`):
```bash
.venv/bin/python scripts/analyze_v4_all.py --out-dir outputs/v4
.venv/bin/python scripts/analyze_v5_breakthrough.py
```

## Known Audit Note (Control A/B Entity-Prefix Confound)
An independent audit identified that `v3_control_a_*` and `v3_control_b_*` contain literal `CtrlAT_`, `CtrlAE_`, and `CtrlB_` entity prefixes in the prompt text (`scripts/build_v3_datasets.py`), which confounds `Contrastive B4` Control A false-positive claims (pending unprefixed GPU prefill re-extraction). All `Raw B4` evaluations, `Raw LORO` architectural depth asymmetry, causal interventions (`<think>` and steering), prompt-language selection asymmetry, and conformal shrinkage theory (Proposition 1 / Theorem 1) are unaffected.
