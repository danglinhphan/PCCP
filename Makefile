.PHONY: test reproduce-v5 verify-latex

test:
	.venv/bin/pytest -q

reproduce-v5:
	.venv/bin/python scripts/analyze_v4_all.py --out-dir outputs/v4
	.venv/bin/python scripts/analyze_v5_breakthrough.py
	.venv/bin/python scripts/build_v4_paper_metrics.py
	.venv/bin/python scripts/analyze_evidence_pairs.py
	.venv/bin/python scripts/analyze_raw_clean_cpu.py
	.venv/bin/python scripts/verify_v4_latex_numbers.py
	uv run --with matplotlib python scripts/plot_v4_figures.py
	uv run --with matplotlib python scripts/plot_overview_figure.py

verify-latex:
	.venv/bin/python scripts/verify_v4_latex_numbers.py
