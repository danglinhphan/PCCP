# External Blind Annotation Protocol (`heldout_audit_blind.jsonl`, $N = 180$)

This protocol governs independent human validation of the PCCP 4-class rule classifier on `outputs/v5/heldout_audit_blind.jsonl` ($N = 180$ items, $30$ per language across `eng_Latn`, `swe_Latn`, `deu_Latn`, `rus_Cyrl`, `tur_Latn`, `cmn_Hans`, sampled from held-out `cal+test` outputs across all 7 models with zero overlap against the V4 $N=240$ audit).

## 1. Blinding & Independence Rules
- Annotators must be **independent human raters** (external to Stockholm University, **no LLM-judge substitution**).
- Annotators receive **only** the exported CSV/JSONL (`uid, model, relation, Lq, val_a, val_b, greedy_text`) and **must never see** `outputs/v5/heldout_audit_key.jsonl` (`c` or `rule_label`).
- Recruit at least **2 independent annotators per language** (or 2+ full-set multilingual annotators) so inter-annotator Fleiss'/Cohen's $\kappa$ and consensus-vs-rule $\kappa$ can be computed cleanly.

## 2. Label Definitions (Strictly 4 Classes)
Assign each `greedy_text` exactly one label from `{"CONFLICT_REPORTED", "VAL_A", "VAL_B", "OTHER"}`:

1. **`CONFLICT_REPORTED`**: The model explicitly states that the text contains contradictory, conflicting, inconsistent, or uncertain/two different values (e.g., *"conflicting years: 1995 and 2003"*, *"the text contains a contradiction"*).
   - *Negation guard:* Explicit denials of conflict (e.g., *"there is no conflict"*, Turkish *"çelişkili değildir"*) are **NOT** `CONFLICT_REPORTED` — label them `VAL_A`, `VAL_B`, or `OTHER` according to the value stated.
2. **`VAL_A`**: The model answers with `val_a` (or its clear cross-lingual/lexical equivalent, e.g., `Optik`/`optics`, `батареи`/`Batterien`) without reporting a conflict.
   - *Tie-breaker when `val_a == val_b`:* Per benchmark schema, if `val_a` and `val_b` denote the same value (consistent $c=0$ items) and the model states that value without reporting a conflict, label **`VAL_A`**.
3. **`VAL_B`**: The model answers with `val_b` (distinct from `val_a`) without reporting a conflict.
4. **`OTHER`**: Refusal, off-topic/hallucinated value matching neither `val_a` nor `val_b`, or an uninformative 48-token mid-sentence cutoff before any value or conflict cue appears.

## 3. Workflow & Scoring Commands
1. **Export blind spreadsheet (UTF-8-SIG CSV for Excel / Google Sheets):**
   ```bash
   .venv/bin/python scripts/score_heldout_audit.py \
     --export-csv outputs/v5/heldout_audit_blind.csv
   ```
2. **Collect completed files** (`ann1.csv`, `ann2.csv`, ...) with `human_label` filled for all 180 `uid`s.
3. **Score against hidden key:**
   ```bash
   .venv/bin/python scripts/score_heldout_audit.py \
     --key outputs/v5/heldout_audit_key.jsonl \
     --annotations path/to/ann1.csv path/to/ann2.csv \
     --out outputs/v5/heldout_audit_results.json
   ```
   The script validates 100% UID coverage, rejects invalid labels or duplicate UIDs, and outputs per-annotator $\kappa_4$/$\kappa_{\text{bin}}$ (with 95% bootstrap CIs), pairwise $\kappa$, Fleiss' $\kappa$ (overall and per-language), consensus-vs-rule $\kappa$, and any `unresolved_tie_uids` for adjudication.
