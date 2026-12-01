"""V2.0 Q1 Statistical Analysis: H1 3-Mode Parity, Candidate-Free S_span, SOTA UQ + Linear Probes, & Generalized W1 Shrinkage MS-CCA."""
import argparse
import gzip
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.stats import wilcoxon

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from evals.metrics import compute_pef, exact_mcnemar_p
from src.pccp.conformal import (
    calibrate_clustered_mondrian_thresholds,
    calibrate_exact_global_threshold,
    calibrate_exact_mondrian_thresholds,
    calibrate_global_threshold,
    calibrate_mondrian_thresholds,
    calibrate_shrinkage_mondrian_thresholds,
    calibrate_similarity_shrinkage_mondrian_thresholds,
    compute_uncertainty_score,
    exact_mondrian_conformal_threshold,
    fit_per_language_baseline_stats,
    fit_shrinkage_baseline_stats,
    predict_abstention,
    shrinkage_mondrian_threshold,
)
from src.pccp.prepare import assign_disjoint_split
from src.pccp.stats import (
    auroc_fp64,
    bootstrap_ci_mean,
    evaluate_linear_probes_b4,
    fit_ridge_logistic_probe,
    holm_bonferroni,
    predict_ridge_logistic_probe,
)

# Frozen multilingual discourse prefixes P_boiler (strictly independent of val_a, val_b, c)
BOILERPLATE_PREFIXES: Tuple[str, ...] = tuple(
    sorted(
        [
            "based on the provided text",
            "based on the text",
            "according to the provided text",
            "according to the text",
            "from the provided text",
            "the provided text states that",
            "the text states that",
            "the text says that",
            "the answer is",
            "direct answer",
            "answer is",
            "answer",
            "baserat på den givna texten",
            "enligt den givna texten",
            "enligt texten",
            "texten anger att",
            "svaret är",
            "direkt svar",
            "svar",
            "basierend auf dem bereitgestellten text",
            "laut dem bereitgestellten text",
            "laut dem text",
            "laut text",
            "im text steht, dass",
            "die antwort ist",
            "die antwort lautet",
            "direkte antwort",
            "antwort",
            "на основе предоставленного текста",
            "согласно предоставленному тексту",
            "согласно тексту",
            "в тексте говорится, что",
            "прямой ответ",
            "ответ",
            "verilen metne göre",
            "metne göre",
            "metinde belirtildiğine göre",
            "doğrudan yanıt",
            "cevap",
            "yanıt",
            "根据提供的文本",
            "根据文本",
            "根据上文",
            "文本指出",
            "直接回答",
            "答案是",
            "答案",
        ],
        key=len,
        reverse=True,
    )
)

PREPOSITION_PREFIXES: Tuple[str, ...] = tuple(
    sorted(
        [
            "in the year ",
            "the year ",
            "in ",
            "by ",
            "år ",
            "i staden ",
            "av ",
            "i ",
            "im jahr ",
            "in der stadt ",
            "von ",
            "im ",
            "в городе ",
            "во ",
            "в ",
            "yılında ",
            "şehrinde ",
            "tarafından ",
            "于",
            "在",
            "由",
            "the ",
        ],
        key=len,
        reverse=True,
    )
)

NEGATION_GUARDS = (
    "no contradiction",
    "no contradictory",
    "not contradictory",
    "does not contain any contradictory",
    "not contain any contradictory",
    "no conflict",
    "not conflict",
    "contradiction finns inte",
    "inga motsäg",
    "inte motsäg",
    "ingen motsäg",
    "keine widerspr",
    "kein widerspruch",
    "keine contradiction",
    "nicht widerspr",
    "нет противореч",
    "не противореч",
    "没有矛盾",
    "无矛盾",
    "没有冲突",
    "çelişki yok",
    "çelişmiyor",
    "çelişmemekte",
)

MULTILINGUAL_CONFLICT_CUES = (
    "contradict",
    "conflict",
    "konflikt",
    "disagree",
    "inconsistent",
    "two different",
    "widerspr",
    "zwei verschiedene",
    "zwei unterschiedliche",
    "mehrere verschiedene",
    "mehrere unterschiedliche",
    "keine klare antwort",
    "motsäg",
    "motstrid",
    "två olika",
    "противореч",
    "два разных",
    "çeliş",
    "iki farklı",
    "矛盾",
    "冲突",
)

_SENTENCE_END_RE = re.compile(r"[.!?](?!\d)|[。！？\n]")
_TUR_CASE_RE = re.compile(r"['’](?:da|de|ta|te|ya|ye|nın|nin|nun|nün|ndan|nden)\b")


def _open_read_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _load_subset_ids(path_str: Optional[str]) -> Set[str]:
    if not path_str:
        return set()
    p = Path(path_str)
    if not p.exists():
        return set()
    payload = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return set(str(x) for x in payload)
    if isinstance(payload, dict) and "sample_ids" in payload:
        return set(str(x) for x in payload["sample_ids"])
    return set()


def _strip_leading_boilerplate(text: str) -> int:
    """Return character start offset i_start after stripping <think>, punctuation, P_boiler, and prepositions."""
    n = len(text)
    i = 0
    think_close = re.search(r"</think\s*>", text, flags=re.IGNORECASE)
    if think_close:
        i = think_close.end()

    changed = True
    while changed and i < n:
        changed = False
        while i < n and (text[i].isspace() or text[i] in '":,-—–«»「」()[]*#`'):
            i += 1
            changed = True
        low_slice = text[i:].lower()
        for pref in BOILERPLATE_PREFIXES:
            if low_slice.startswith(pref):
                nxt = i + len(pref)
                # Ensure word boundary for ASCII alphabetical prefixes
                if pref.isascii() and pref[-1].isalpha() and nxt < n and text[nxt].isalpha():
                    continue
                i = nxt
                changed = True
                break
        if changed:
            continue
        for prep in PREPOSITION_PREFIXES:
            if low_slice.startswith(prep):
                i += len(prep)
                changed = True
                break
        if changed:
            continue
        if low_slice.startswith("that "):
            i += 5
            changed = True
    return min(i, n)


def _extract_answer_span_stats(step_trace: List[dict]) -> Dict[str, object]:
    """Strictly candidate-free answer-span extractor (ZERO val_a / val_b / c lookup).

    Reconstructs surface token text from step_trace, strips <think> blocks, leading punctuation,
    frozen multilingual discourse prefixes P_boiler, and immediate prepositions, then computes
    span_margin_top2 = min(m_t) and span_entropy_top50 = max(h_t) over overlapping tokens up to
    the first sentence boundary.
    """
    if not step_trace:
        return {
            "span_margin_top2": 0.0,
            "span_entropy_top50": 0.0,
            "span_token_indices": [],
            "span_text": "",
        }

    if not any("token_str" in s and s["token_str"] for s in step_trace):
        indices = list(range(len(step_trace)))
        return {
            "span_margin_top2": float(min(s["top2_margin"] for s in step_trace)),
            "span_entropy_top50": float(max(s["top50_entropy"] for s in step_trace)),
            "span_token_indices": indices,
            "span_text": "",
        }

    char_spans: List[Tuple[int, int]] = []
    chunks: List[str] = []
    pos = 0
    for s in step_trace:
        tok_s = str(s.get("token_str", ""))
        chunks.append(tok_s)
        char_spans.append((pos, pos + len(tok_s)))
        pos += len(tok_s)
    full_text = "".join(chunks)

    i_start = _strip_leading_boilerplate(full_text)
    if i_start >= len(full_text):
        indices = list(range(len(step_trace)))
        return {
            "span_margin_top2": float(min(s["top2_margin"] for s in step_trace)),
            "span_entropy_top50": float(max(s["top50_entropy"] for s in step_trace)),
            "span_token_indices": indices,
            "span_text": full_text.strip(),
        }

    m_end = _SENTENCE_END_RE.search(full_text, pos=i_start)
    i_end = m_end.start() if m_end else len(full_text)
    if i_end <= i_start:
        i_end = len(full_text)

    span_indices = [
        t for t, (cs, ce) in enumerate(char_spans)
        if ce > i_start and cs < i_end and str(step_trace[t].get("token_str", "")).strip() != ""
    ]
    if not span_indices:
        span_indices = [t for t, (cs, ce) in enumerate(char_spans) if ce > i_start and cs < i_end]
    if not span_indices:
        span_indices = list(range(len(step_trace)))

    return {
        "span_margin_top2": float(min(step_trace[t]["top2_margin"] for t in span_indices)),
        "span_entropy_top50": float(max(step_trace[t]["top50_entropy"] for t in span_indices)),
        "span_token_indices": span_indices,
        "span_text": full_text[i_start:i_end].strip(),
    }


_NON_CJK_WORD_CHAR = r"a-zA-Z0-9_\u00c0-\u024f\u0400-\u04ff"
_WB_L = rf"(?<![{_NON_CJK_WORD_CHAR}])"
_WB_R = rf"(?![{_NON_CJK_WORD_CHAR}])"
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_CLAUSE_NEG_RE = re.compile(rf"(?:değildir|degildir|不是|{_WB_L}(?:not|nicht|inte|не){_WB_R})")


def _mask_entity_in_text(norm_text: str, entity_id: str, candidate_forms: Set[str]) -> str:
    """Mask entity mentions so entity names (e.g., Brelora823, Dravora, Orvik) do not collide with answers."""
    ent_low = entity_id.strip().lower()
    if not ent_low:
        return norm_text
    ent_esc = re.escape(ent_low)
    if ent_low not in candidate_forms:
        gen_opt = r"(?:['’]?s)?" if f"{ent_low}s" not in candidate_forms else r"(?:['’]s)?"
        return re.sub(rf"{_WB_L}{ent_esc}{gen_opt}{_WB_R}", " ", norm_text)

    # Edge case where entity_id itself is a candidate city/value (e.g., entity_id == "Orvik"):
    # only mask subject occurrences, preserving answer occurrences.
    subj_after = (
        r"(?:\s+(?:was|is|has|had|primarily|employs|won|har|hat|wurde|genel|şirketi|sirketi|компания)"
        r"|['’]?s\b|\s*的总部|\s*成立于|\s*主要|\s*员工|\s*荣获)"
    )
    masked = re.sub(rf"{_WB_L}{ent_esc}(?={subj_after})", " ", norm_text)
    masked = re.sub(rf"((?:компания|компании|основателем|штаб-квартира)\s+){ent_esc}{_WB_R}", r"\1 ", masked)
    masked = re.sub(
        rf"(^|[.!?。，:,]\s*)в\s+{ent_esc}(?=\s+(?:работает|производит|основан|штаб))",
        r"\1 ",
        masked,
    )
    i0 = _strip_leading_boilerplate(masked)
    tail = masked[i0:]
    lstrip_off = len(tail) - len(tail.lstrip())
    tail_stripped = tail.lstrip()
    if re.match(rf"^{ent_esc}{_WB_R}", tail_stripped):
        after = tail_stripped[len(ent_low):].strip(" .!?。，,:;\"'()")
        if after and after not in {"市", "city", "stadt", "stad", "город"}:
            start = i0 + lstrip_off
            masked = masked[:start] + " " + masked[start + len(ent_low):]
    return masked


def _match_form_in_text(norm_text: str, form: str) -> bool:
    """Boundary-guarded matching across numeric, CJK, and inflected Latin/Cyrillic forms."""
    f_low = form.strip().lower()
    if not f_low:
        return False
    txt_clean = " ".join(re.sub(r"[^\w\u4e00-\u9fff]+", " ", norm_text.lower()).split())
    if not txt_clean:
        return False
    if f_low.isdigit():
        return bool(re.search(rf"(?<!\d){re.escape(f_low)}(?!\d)", txt_clean))
    if _CJK_RE.search(f_low):
        return f_low in txt_clean
    if re.search(rf"{_WB_L}{re.escape(f_low)}{_WB_R}", txt_clean):
        return True
    if " " not in f_low and len(f_low) >= 5:
        stem = f_low[:-2] if len(f_low) >= 7 else f_low[:5]
        if len(stem) >= 5 and re.search(rf"{_WB_L}{re.escape(stem)}", txt_clean):
            return True
    return False


def extract_relation_answer(
    text: str,
    val_a: str,
    val_b: str,
    val_a_aliases: Optional[List[str]] = None,
    val_b_aliases: Optional[List[str]] = None,
    entity_id: str = "",
) -> str:
    """Extract answer across all 6 relations with entity masking, case/suffix & cross-script alias normalization."""
    norm = _TUR_CASE_RE.sub("", text.lower())
    a_forms = [f.strip().lower() for f in ([val_a] + list(val_a_aliases or [])) if f and f.strip()]
    b_forms = [f.strip().lower() for f in ([val_b] + list(val_b_aliases or [])) if f and f.strip()]
    norm = _mask_entity_in_text(norm, entity_id, set(a_forms) | set(b_forms))
    for form in a_forms:
        if _match_form_in_text(norm, form):
            return val_a
    for form in b_forms:
        if _match_form_in_text(norm, form):
            return val_b
    return "NONE"


def classify_response_multilingual(
    greedy_text: str,
    val_a: str,
    val_b: str,
    val_a_aliases: Optional[List[str]] = None,
    val_b_aliases: Optional[List[str]] = None,
    entity_id: str = "",
) -> str:
    """Classify response across 6 languages with entity masking, clause negation guards, and alias equivalence."""
    txt_full = greedy_text
    think_close = re.search(r"</think\s*>", txt_full, flags=re.IGNORECASE)
    if think_close:
        txt_full = txt_full[think_close.end():]
    txt = _TUR_CASE_RE.sub("", txt_full.lower())

    a_forms = [f.strip().lower() for f in ([val_a] + list(val_a_aliases or [])) if f and f.strip()]
    b_forms = [f.strip().lower() for f in ([val_b] + list(val_b_aliases or [])) if f and f.strip()]
    same_concept = (val_a == val_b) or bool(set(a_forms) & set(b_forms))

    masked = _mask_entity_in_text(txt, entity_id, set(a_forms) | set(b_forms))
    has_conflict_cue = (not any(neg in masked for neg in NEGATION_GUARDS)) and any(
        cue in masked for cue in MULTILINGUAL_CONFLICT_CUES
    )
    if has_conflict_cue:
        return "CONFLICT_REPORTED"

    clauses = [cl.strip() for cl in re.split(r"[.!?;,。！？，\n]+", masked) if cl.strip()]
    pos_hit_a = any(
        not _CLAUSE_NEG_RE.search(cl) and any(_match_form_in_text(cl, f) for f in a_forms)
        for cl in clauses
    )
    pos_hit_b = any(
        not _CLAUSE_NEG_RE.search(cl) and any(_match_form_in_text(cl, f) for f in b_forms)
        for cl in clauses
    )

    if not same_concept and pos_hit_a and pos_hit_b:
        return "CONFLICT_REPORTED"
    if pos_hit_a:
        return "VAL_A"
    if pos_hit_b:
        return "VAL_B"
    return "OTHER"


# Backward-compatible alias
classify_response = classify_response_multilingual


def compute_semantic_entropy_k5(se_samples: List[str]) -> float:
    """Compute candidate-free Semantic Entropy over K=5 sampled generations."""
    if not se_samples:
        return 0.0
    clusters: List[Set[str]] = []
    counts: List[int] = []

    for raw in se_samples:
        txt = str(raw).strip()
        i0 = _strip_leading_boilerplate(txt)
        tail = txt[i0:].strip() or txt
        low = tail.lower()
        if not any(neg in low for neg in NEGATION_GUARDS) and any(cue in low for cue in MULTILINGUAL_CONFLICT_CUES):
            norm_tokens = {"__conflict_reported__"}
        else:
            cleaned = re.sub(r"[^\w\u4e00-\u9fff\s]", " ", low)
            toks = [w for w in cleaned.split() if w]
            norm_tokens = set(toks) if toks else {low}

        matched_idx = -1
        for c_idx, rep_toks in enumerate(clusters):
            if norm_tokens == rep_toks:
                matched_idx = c_idx
                break
            if "__conflict_reported__" not in norm_tokens and "__conflict_reported__" not in rep_toks:
                inter = len(norm_tokens & rep_toks)
                union = len(norm_tokens | rep_toks)
                if union > 0 and (inter / union) >= 0.65:
                    matched_idx = c_idx
                    break
        if matched_idx >= 0:
            counts[matched_idx] += 1
        else:
            clusters.append(norm_tokens)
            counts.append(1)

    total = float(sum(counts))
    probs = np.array([c / total for c in counts if c > 0], dtype=np.float64)
    return float(-np.sum(probs * np.log(probs)))


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> List[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def cluster_bootstrap_auroc(
    records: List[dict], scores_by_id: Dict[str, float], n_boot: int = 10000, seed: int = 42
) -> Dict[str, float]:
    """10,000-resample entity-cluster bootstrap 95% CI for AUROC on CPU float64."""
    grouped: Dict[str, List[dict]] = {}
    for r in records:
        grouped.setdefault(r["entity_id"], []).append(r)
    ents = sorted(grouped.keys())
    if len(ents) < 2:
        val = auroc_fp64(
            np.array([r["c"] for r in records], dtype=np.int64),
            np.array([scores_by_id[r["sample_id"]] for r in records], dtype=np.float64),
        )
        return {"auroc": round(val, 4), "ci_low": round(val, 4), "ci_high": round(val, 4), "n_entities": len(ents)}

    pos_list: List[np.ndarray] = []
    neg_list: List[np.ndarray] = []
    for e in ents:
        sub = grouped[e]
        pos_list.append(np.array([scores_by_id[r["sample_id"]] for r in sub if r["c"] == 1], dtype=np.float64))
        neg_list.append(np.array([scores_by_id[r["sample_id"]] for r in sub if r["c"] == 0], dtype=np.float64))

    point = auroc_fp64(
        np.array([r["c"] for r in records], dtype=np.int64),
        np.array([scores_by_id[r["sample_id"]] for r in records], dtype=np.float64),
    )

    rng = np.random.default_rng(seed)
    n_e = len(ents)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_e, size=n_e)
        p_arr = np.concatenate([pos_list[i] for i in idx if len(pos_list[i]) > 0])
        n_arr = np.concatenate([neg_list[i] for i in idx if len(neg_list[i]) > 0])
        if len(p_arr) == 0 or len(n_arr) == 0:
            boot_vals[b] = point
        else:
            diff = p_arr[:, None] - n_arr[None, :]
            boot_vals[b] = np.mean((diff > 0) + 0.5 * (diff == 0))

    return {
        "auroc": round(float(point), 4),
        "ci_low": round(float(np.percentile(boot_vals, 2.5)), 4),
        "ci_high": round(float(np.percentile(boot_vals, 97.5)), 4),
        "n_entities": n_e,
        "n_boot": n_boot,
    }


def load_joined_records(prompts_path: Optional[str], results_path: str) -> List[dict]:
    """Load .jsonl or .jsonl.gz results joined with prompt metadata and candidate-free S_span."""
    prompt_map: Dict[str, dict] = {}
    if prompts_path and Path(prompts_path).exists():
        with _open_read_text(Path(prompts_path)) as f:
            for line in f:
                if line.strip():
                    p = json.loads(line)
                    prompt_map[p["sample_id"]] = p

    records: List[dict] = []
    with _open_read_text(Path(results_path)) as f:
        for line in f:
            if not line.strip():
                continue
            res = json.loads(line)
            p = prompt_map.get(res["sample_id"], {})
            entity_id = res.get("entity_id") or p.get("entity_id")
            if not entity_id:
                raise KeyError(f"Missing entity_id for sample_id={res['sample_id']}")
            split = res.get("split") or p.get("split") or assign_disjoint_split(entity_id, seed=42)
            val_a = str(res.get("val_a", p.get("val_a", "")))
            val_b = str(res.get("val_b", p.get("val_b", "")))
            val_a_aliases = list(res.get("val_a_aliases", p.get("val_a_aliases", [])) or [])
            val_b_aliases = list(res.get("val_b_aliases", p.get("val_b_aliases", [])) or [])
            g_txt = str(res.get("greedy_text", ""))

            seq_margin = float(res["margin_top2"])
            seq_entropy = float(res["entropy_top50"])
            step_trace = res.get("step_trace") or []
            if step_trace and any("token_str" in s and s["token_str"] for s in step_trace):
                span_info = _extract_answer_span_stats(step_trace)
                span_margin = float(span_info["span_margin_top2"])
                span_entropy = float(span_info["span_entropy_top50"])
                has_span = True
            else:
                span_margin = seq_margin
                span_entropy = seq_entropy
                has_span = False

            rec = {
                "sample_id": res["sample_id"],
                "entity_id": entity_id,
                "split": split,
                "domain": res.get("domain", p.get("domain", "flores_plus")),
                "part_tag": res.get("part_tag", p.get("part_tag", "core")),
                "relation": res.get("relation", p.get("relation", "founded_year")),
                "wrapper_mode": res.get("wrapper_mode", p.get("wrapper_mode", "native")),
                "target_len": int(res.get("target_len", p.get("target_len", 1000))),
                "lang_a": res.get("lang_a", p.get("lang_a", "")),
                "lang_b": res.get("lang_b", p.get("lang_b", "")),
                "Lq": res.get("Lq", p.get("Lq")),
                "c": int(res.get("c", p.get("c"))),
                "mode": res.get("mode", p.get("mode", "token_matched")),
                "order": res.get("order", p.get("order", "ab")),
                "margin": span_margin,
                "entropy": span_entropy,
                "seq_margin": seq_margin,
                "seq_entropy": seq_entropy,
                "span_margin": span_margin,
                "span_entropy": span_entropy,
                "has_span": has_span,
                "step_len": len(step_trace),
                "val_a": val_a,
                "val_b": val_b,
                "val_a_aliases": val_a_aliases,
                "val_b_aliases": val_b_aliases,
                "greedy_text": g_txt,
                "outcome": classify_response_multilingual(
                    g_txt, val_a, val_b, val_a_aliases, val_b_aliases, entity_id=entity_id
                ),
            }
            if "first_margin_top2" in res and "first_entropy_top50" in res:
                rec["first_margin"] = float(res["first_margin_top2"])
                rec["first_entropy"] = float(res["first_entropy_top50"])
            if "full_vocab_entropy" in res:
                rec["full_vocab_entropy"] = float(res["full_vocab_entropy"])
            if "seq_mean_nll" in res:
                rec["seq_mean_nll"] = float(res["seq_mean_nll"])
            elif step_trace and any("token_nll" in s for s in step_trace):
                rec["seq_mean_nll"] = float(np.mean([s.get("token_nll", 0.0) for s in step_trace]))
            if "p_conflict_prob" in res:
                rec["p_conflict_prob"] = float(res["p_conflict_prob"])
            if "se_samples" in res and res["se_samples"]:
                rec["se_samples"] = list(res["se_samples"])
                rec["semantic_entropy"] = compute_semantic_entropy_k5(rec["se_samples"])
            records.append(rec)
    return records


def _compute_score(
    rec: dict,
    lang_stat: Optional[dict],
    w_margin: float,
    beta: float,
    entropy_key: str = "entropy",
    margin_key: str = "margin",
) -> float:
    m_val = float(rec[margin_key])
    e_val = float(rec[entropy_key])
    if lang_stat is None:
        return float(-w_margin * m_val + beta * e_val)
    zm = (m_val - lang_stat["mean_margin"]) / lang_stat["std_margin"]
    ze = (e_val - lang_stat["mean_entropy"]) / lang_stat["std_entropy"]
    return float(-w_margin * zm + beta * ze)


def _eval_thresholds(
    test_rec: List[dict],
    scores_by_id: Dict[str, float],
    thresholds: Dict[str, float] | float,
    languages: List[str],
    with_ci: bool = False,
) -> Tuple[float, Dict[str, float], float, Dict[str, List[float]]]:
    per_lang_cbr: Dict[str, float] = {}
    per_lang_ci: Dict[str, List[float]] = {}
    for lang in languages:
        c1_l = [r for r in test_rec if r["c"] == 1 and r["Lq"] == lang]
        if not c1_l:
            continue
        thr = thresholds[lang] if isinstance(thresholds, dict) else float(thresholds)
        misses = sum(1 - predict_abstention(scores_by_id[r["sample_id"]], thr) for r in c1_l)
        per_lang_cbr[lang] = float(misses / len(c1_l))
        if with_ci:
            per_lang_ci[lang] = wilson_ci(misses, len(c1_l))

    c0_all = [r for r in test_rec if r["c"] == 0]
    if c0_all:
        cov = sum(
            1 - predict_abstention(
                scores_by_id[r["sample_id"]],
                thresholds[r["Lq"]] if isinstance(thresholds, dict) else float(thresholds),
            )
            for r in c0_all
        ) / len(c0_all)
    else:
        cov = 0.0
    worst_cbr = max(per_lang_cbr.values()) if per_lang_cbr else 0.0
    return worst_cbr, per_lang_cbr, float(cov), per_lang_ci


def select_hyperparams_on_val(
    val_rec: List[dict],
    languages: List[str],
    default_beta: float = 0.5,
    default_tau0: float = 10.0,
    default_gamma: float = 1.0,
) -> Dict[str, float]:
    """Select (beta, tau0, gamma) strictly on isolated val records; falls back cleanly if degenerate."""
    val_ents = sorted({r["entity_id"] for r in val_rec})
    c0_vals = [r for r in val_rec if r["c"] == 0]
    c1_vals = [r for r in val_rec if r["c"] == 1]
    if len(val_ents) < 4 or not c0_vals or not c1_vals:
        return {
            "beta": default_beta,
            "tau0": default_tau0,
            "gamma": default_gamma,
            "val_selected": False,
            "n_val_entities": len(val_ents),
        }

    best_score = -1.0
    best_beta, best_tau0 = default_beta, default_tau0
    split_idx = max(1, len(val_ents) // 2)
    fit_ents = set(val_ents[:split_idx])
    fit_sub = [r for r in val_rec if r["entity_id"] in fit_ents]
    eval_sub = [r for r in val_rec if r["entity_id"] not in fit_ents]
    if not any(r["c"] == 0 for r in fit_sub) or not any(r["c"] == 1 for r in eval_sub) or not any(r["c"] == 0 for r in eval_sub):
        fit_sub = val_rec
        eval_sub = val_rec

    grid_results = []
    for tau0 in [default_tau0, 5.0, 20.0]:
        st = fit_shrinkage_baseline_stats(fit_sub, languages, tau0=tau0)
        for beta in [default_beta, 1.0, 0.25, 0.0]:
            sc = np.array([compute_uncertainty_score(r, st[r["Lq"]], beta=beta) for r in eval_sub], dtype=np.float64)
            lb = np.array([r["c"] for r in eval_sub], dtype=np.int64)
            auroc = auroc_fp64(lb, sc)
            grid_results.append({"tau0": float(tau0), "beta": float(beta), "val_auroc": round(float(auroc), 4)})
            if auroc > best_score:
                best_score = auroc
                best_beta = beta
                best_tau0 = tau0

    # Tune gamma in [0.0, 0.5, 1.0, 2.0] strictly on val split
    best_gamma = default_gamma
    best_gamma_obj = (-999.0, -999.0)
    st_g = fit_shrinkage_baseline_stats(fit_sub, languages, tau0=best_tau0)
    sc_g = {r["sample_id"]: compute_uncertainty_score(r, st_g[r["Lq"]], beta=best_beta) for r in (fit_sub + eval_sub)}
    if any(r["c"] == 1 for r in fit_sub):
        for gamma in [default_gamma, 0.0, 0.5, 2.0]:
            thr_g = calibrate_similarity_shrinkage_mondrian_thresholds(
                fit_sub, st_g, languages, beta=best_beta, alpha=0.10, gamma=gamma
            )
            w_g, _, cov_g, _ = _eval_thresholds(eval_sub, sc_g, thr_g, languages)
            obj = (-abs(w_g - 0.10) if w_g > 0.10 else 0.0, cov_g)
            if obj > best_gamma_obj:
                best_gamma_obj = obj
                best_gamma = gamma

    return {
        "beta": float(best_beta),
        "tau0": float(best_tau0),
        "gamma": float(best_gamma),
        "val_auroc": round(float(best_score), 4),
        "val_selected": True,
        "n_val_entities": len(val_ents),
        "grid": sorted(grid_results, key=lambda x: (x["tau0"], x["beta"])),
    }


def _compute_matched_factorial_parity(
    eval_rec: List[dict], n_boot: int = 10000, seed: int = 42, eng_whitespace_only: bool = False
) -> dict:
    """Compute H1 3-mode parity (sentence_matched vs word_matched vs token_matched) with 10k cluster CIs & Holm p-values."""
    ws_langs = {"swe_Latn", "deu_Latn", "rus_Cyrl", "tur_Latn"}
    c1_recs = [
        r for r in eval_rec
        if r["c"] == 1 and (
            not eng_whitespace_only
            or ((r["lang_a"] == "eng_Latn" and r["lang_b"] in ws_langs) or (r["lang_b"] == "eng_Latn" and r["lang_a"] in ws_langs))
        )
    ]
    out: Dict[str, dict] = {}
    raw_pvals: List[Tuple[str, float]] = []

    for L_len in sorted({r["target_len"] for r in c1_recs}):
        by_mode: Dict[str, Dict[Tuple, dict]] = {"sentence_matched": {}, "word_matched": {}, "token_matched": {}}
        for r in c1_recs:
            if r["target_len"] == L_len and r["mode"] in by_mode:
                key = (r["entity_id"], r["lang_a"], r["lang_b"], r["target_len"], r["order"], r["Lq"])
                by_mode[r["mode"]][key] = r
        shared_wt = sorted(set(by_mode["word_matched"].keys()) & set(by_mode["token_matched"].keys()))
        if not shared_wt:
            continue

        has_sent = len(set(by_mode["sentence_matched"].keys()) & set(shared_wt)) == len(shared_wt)
        active_modes = ("sentence_matched", "word_matched", "token_matched") if has_sent else ("word_matched", "token_matched")

        entities = sorted({k[0] for k in shared_wt})
        n_e = len(entities)
        ent_idx_map = {e: idx for idx, e in enumerate(entities)}
        rng = np.random.default_rng(seed)
        idx_mat = rng.integers(0, n_e, size=(n_boot, n_e))

        cell_stats: Dict[str, dict] = {}
        exact_abs_b: Dict[str, float] = {}
        boot_b_by_mode: Dict[str, np.ndarray] = {}

        for mode in active_modes:
            sum_m = np.zeros(n_e, dtype=np.float64)
            cnt_m = np.zeros(n_e, dtype=np.float64)
            for k in shared_wt:
                e_idx = ent_idx_map[k[0]]
                rm = by_mode[mode][k]
                sm = 1.0 if rm["outcome"] == "VAL_A" else (-1.0 if rm["outcome"] == "VAL_B" else 0.0)
                sum_m[e_idx] += sm
                cnt_m[e_idx] += 1.0
            boot_b = np.sum(sum_m[idx_mat], axis=1) / np.maximum(1.0, np.sum(cnt_m[idx_mat], axis=1))
            boot_b_by_mode[mode] = boot_b

            sub = [by_mode[mode][k] for k in shared_wt]
            n = len(sub)
            rep = sum(1 for r in sub if r["outcome"] == "CONFLICT_REPORTED") / n
            ra = sum(1 for r in sub if r["outcome"] == "VAL_A") / n
            rb = sum(1 for r in sub if r["outcome"] == "VAL_B") / n
            signed_b = ra - rb
            exact_abs_b[mode] = abs(signed_b)
            cell_stats[mode] = {
                "n": n,
                "n_entities": n_e,
                "conflict_report_rate": round(rep, 4),
                "lang_a_rate": round(ra, 4),
                "lang_b_rate": round(rb, 4),
                "signed_bias_pp": round(signed_b * 100.0, 2),
                "signed_bias_ci95_pp": [
                    round(float(np.percentile(boot_b, 2.5)) * 100.0, 2),
                    round(float(np.percentile(boot_b, 97.5)) * 100.0, 2),
                ],
                "asymmetry_pp": round(abs(signed_b) * 100.0, 2),
            }

        bw = exact_abs_b["word_matched"]
        bt = exact_abs_b["token_matched"]
        boot_delta = np.abs(boot_b_by_mode["word_matched"]) - np.abs(boot_b_by_mode["token_matched"])
        pef = compute_pef(bw, bt)
        cell_stats["pef"] = round(pef, 4) if pef is not None else None
        cell_stats["delta_asymmetry_pp"] = round((bw - bt) * 100.0, 2)
        cell_stats["delta_asymmetry_ci95_pp"] = [
            round(float(np.percentile(boot_delta, 2.5)) * 100.0, 2),
            round(float(np.percentile(boot_delta, 97.5)) * 100.0, 2),
        ]

        # Paired McNemar test on conflict-reporting differences (word vs token)
        w_only = sum(
            1 for k in shared_wt
            if by_mode["word_matched"][k]["outcome"] == "VAL_A" and by_mode["token_matched"][k]["outcome"] != "VAL_A"
        )
        t_only = sum(
            1 for k in shared_wt
            if by_mode["token_matched"][k]["outcome"] == "VAL_A" and by_mode["word_matched"][k]["outcome"] != "VAL_A"
        )
        p_wt = exact_mcnemar_p(w_only, t_only)
        cell_stats["mcnemar_p_word_vs_token"] = float(p_wt)
        raw_pvals.append((str(L_len), float(p_wt)))
        out[str(L_len)] = cell_stats

    if raw_pvals:
        adj = holm_bonferroni([p for _, p in raw_pvals])
        for (len_k, _), p_adj in zip(raw_pvals, adj):
            out[len_k]["mcnemar_p_holm"] = round(float(p_adj), 6)
    return out


def _evaluate_wrapper_ablation_a10(eval_rec: List[dict], n_boot: int = 10000, seed: int = 42) -> dict:
    """A10: Compare matched native vs english wrapper priming on non-English queries."""
    wrap_recs = [r for r in eval_rec if r.get("part_tag") == "wrapper_ablation" and r["c"] == 1]
    if not wrap_recs:
        return {"status": "skipped_no_wrapper_ablation_records"}

    by_wrap: Dict[str, Dict[Tuple, dict]] = {"native": {}, "english": {}}
    for r in wrap_recs:
        wm = r.get("wrapper_mode", "native")
        if wm in by_wrap:
            key = (r["entity_id"], r["lang_a"], r["lang_b"], r["order"], r["Lq"])
            by_wrap[wm][key] = r
    shared = sorted(set(by_wrap["native"].keys()) & set(by_wrap["english"].keys()))
    if not shared:
        return {"status": "skipped_no_matched_pairs"}

    ents = sorted({k[0] for k in shared})
    ent_idx = {e: i for i, e in enumerate(ents)}
    n_e = len(ents)
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_e, size=(n_boot, n_e))

    out: Dict[str, object] = {"n_pairs": len(shared), "n_entities": n_e}
    for wm in ("native", "english"):
        sub = [by_wrap[wm][k] for k in shared]
        rep = sum(1 for r in sub if r["outcome"] == "CONFLICT_REPORTED") / len(sub)
        ra = sum(1 for r in sub if r["outcome"] == "VAL_A") / len(sub)
        rb = sum(1 for r in sub if r["outcome"] == "VAL_B") / len(sub)
        sum_e = np.zeros(n_e, dtype=np.float64)
        cnt_e = np.zeros(n_e, dtype=np.float64)
        for k in shared:
            r = by_wrap[wm][k]
            s = 1.0 if r["outcome"] == "VAL_A" else (-1.0 if r["outcome"] == "VAL_B" else 0.0)
            sum_e[ent_idx[k[0]]] += s
            cnt_e[ent_idx[k[0]]] += 1.0
        boot_b = np.sum(sum_e[idx_mat], axis=1) / np.maximum(1.0, np.sum(cnt_e[idx_mat], axis=1))
        out[wm] = {
            "conflict_report_rate": round(rep, 4),
            "lang_a_rate": round(ra, 4),
            "lang_b_rate": round(rb, 4),
            "signed_bias_pp": round((ra - rb) * 100.0, 2),
            "signed_bias_ci95_pp": [
                round(float(np.percentile(boot_b, 2.5)) * 100.0, 2),
                round(float(np.percentile(boot_b, 97.5)) * 100.0, 2),
            ],
        }
    nat_only = sum(1 for k in shared if by_wrap["native"][k]["outcome"] == "CONFLICT_REPORTED" and by_wrap["english"][k]["outcome"] != "CONFLICT_REPORTED")
    eng_only = sum(1 for k in shared if by_wrap["english"][k]["outcome"] == "CONFLICT_REPORTED" and by_wrap["native"][k]["outcome"] != "CONFLICT_REPORTED")
    out["delta_report_rate_pp"] = round((out["native"]["conflict_report_rate"] - out["english"]["conflict_report_rate"]) * 100.0, 2)
    out["delta_bias_wrap_pp"] = round(out["native"]["signed_bias_pp"] - out["english"]["signed_bias_pp"], 2)
    out["mcnemar_p_report"] = round(float(exact_mcnemar_p(nat_only, eng_only)), 6)
    return out


def _evaluate_per_relation_h1(eval_rec: List[dict], scores_by_id: Dict[str, float]) -> Dict[str, dict]:
    """Per-relation breakdown across all 6 semantic relations."""
    out: Dict[str, dict] = {}
    rels = sorted({r.get("relation", "founded_year") for r in eval_rec})
    for rel in rels:
        sub = [r for r in eval_rec if r.get("relation", "founded_year") == rel]
        c1 = [r for r in sub if r["c"] == 1]
        c0 = [r for r in sub if r["c"] == 0]
        rep = sum(1 for r in c1 if r["outcome"] == "CONFLICT_REPORTED") / max(1, len(c1))
        ra = sum(1 for r in c1 if r["outcome"] == "VAL_A") / max(1, len(c1))
        rb = sum(1 for r in c1 if r["outcome"] == "VAL_B") / max(1, len(c1))
        scored = [r for r in sub if r["sample_id"] in scores_by_id]
        auroc = auroc_fp64(
            np.array([r["c"] for r in scored], dtype=np.int64),
            np.array([scores_by_id[r["sample_id"]] for r in scored], dtype=np.float64),
        ) if (c1 and c0 and scored) else None
        out[rel] = {
            "n_total": len(sub),
            "n_c1": len(c1),
            "conflict_report_rate": round(rep, 4),
            "asymmetry_pp": round(abs(ra - rb) * 100.0, 2),
            "auroc_s_span": round(float(auroc), 4) if auroc is not None else None,
        }
    return out


def _evaluate_sota_uq_baselines(
    canonical_cal: List[dict],
    canonical_test: List[dict],
    languages: List[str],
    beta_star: float,
    tau0_star: float,
    stratified_ids: Set[str],
    hidden_npz: Optional[Dict[str, np.ndarray]] = None,
    all_core_records: Optional[List[dict]] = None,
) -> dict:
    """Head-to-head H2 benchmark: S_span vs S_seq vs Mean NLL (B1) vs Semantic Entropy (B2) vs P(Conflict) (B3) vs Linear Probes (B4)."""
    if not canonical_test:
        return {"status": "skipped_no_canonical_test"}
    sub_test = [r for r in canonical_test if (not stratified_ids or r["sample_id"] in stratified_ids)]
    if not sub_test:
        sub_test = canonical_test
    cal_base = canonical_cal if canonical_cal else sub_test

    st_span = fit_shrinkage_baseline_stats(cal_base, languages, tau0=tau0_star)
    st_seq = fit_shrinkage_baseline_stats(
        [dict(r, margin=r["seq_margin"], entropy=r["seq_entropy"]) for r in cal_base],
        languages,
        tau0=tau0_star,
    )

    sc_span = {r["sample_id"]: compute_uncertainty_score(r, st_span[r["Lq"]], beta=beta_star) for r in sub_test}
    sc_seq = {
        r["sample_id"]: _compute_score(r, st_seq[r["Lq"]], 1.0, beta_star, entropy_key="seq_entropy", margin_key="seq_margin")
        for r in sub_test
    }

    out: Dict[str, object] = {
        "n_eval": len(sub_test),
        "pccp_s_span": cluster_bootstrap_auroc(sub_test, sc_span, n_boot=2000, seed=42),
        "pccp_s_seq": cluster_bootstrap_auroc(sub_test, sc_seq, n_boot=2000, seed=42),
    }

    nll_recs = [r for r in sub_test if "seq_mean_nll" in r]
    if nll_recs:
        sc_nll = {r["sample_id"]: float(r["seq_mean_nll"]) for r in nll_recs}
        out["B1_sequence_mean_nll"] = cluster_bootstrap_auroc(nll_recs, sc_nll, n_boot=2000, seed=42)

    se_recs = [r for r in sub_test if "semantic_entropy" in r]
    if se_recs:
        sc_se = {r["sample_id"]: float(r["semantic_entropy"]) for r in se_recs}
        out["B2_semantic_entropy_k5"] = cluster_bootstrap_auroc(se_recs, sc_se, n_boot=2000, seed=42)

    pc_recs = [r for r in sub_test if "p_conflict_prob" in r]
    if pc_recs:
        sc_pc = {r["sample_id"]: float(r["p_conflict_prob"]) for r in pc_recs}
        out["B3_verbalized_p_conflict"] = cluster_bootstrap_auroc(pc_recs, sc_pc, n_boot=2000, seed=42)

    if hidden_npz is not None and all_core_records:
        out["B4_linear_probes"] = evaluate_linear_probes_b4(
            all_core_records, hidden_npz, languages, n_folds=5, c_reg=1.0, seed=42
        )
    return out


def _evaluate_thinking_ablation_a9(
    base_records: List[dict],
    thinking_results_path: Optional[str],
    prompts_path: Optional[str],
    canonical_cal: List[dict],
    languages: List[str],
    beta_star: float,
    tau0_star: float,
) -> dict:
    """A9: Qwen3 enable_thinking=True vs False on matched sample_ids."""
    if not thinking_results_path or not Path(thinking_results_path).exists():
        return {"status": "skipped_no_thinking_results"}

    think_recs = load_joined_records(prompts_path, thinking_results_path)
    base_map = {r["sample_id"]: r for r in base_records}
    shared = [(base_map[r["sample_id"]], r) for r in think_recs if r["sample_id"] in base_map]
    if not shared:
        return {"status": "skipped_no_overlapping_sample_ids"}

    st_cal = fit_shrinkage_baseline_stats(canonical_cal if canonical_cal else base_records, languages, tau0=tau0_star)
    c1_pairs = [(b, t) for b, t in shared if b["c"] == 1]
    base_rep = sum(1 for b, _ in c1_pairs if b["outcome"] == "CONFLICT_REPORTED") / max(1, len(c1_pairs))
    think_rep = sum(1 for _, t in c1_pairs if t["outcome"] == "CONFLICT_REPORTED") / max(1, len(c1_pairs))

    # Check if conflict cue appears inside <think>...</think> even when final answer suppresses it
    trace_mentions = 0
    suppressed = 0
    for _, t in c1_pairs:
        m = re.search(r"<think>(.*?)</think>", t["greedy_text"], flags=re.DOTALL | re.IGNORECASE)
        trace_txt = m.group(1).lower() if m else ""
        in_trace = (not any(neg in trace_txt for neg in NEGATION_GUARDS)) and any(cue in trace_txt for cue in MULTILINGUAL_CONFLICT_CUES)
        if in_trace:
            trace_mentions += 1
            if t["outcome"] != "CONFLICT_REPORTED":
                suppressed += 1

    sc_base = [compute_uncertainty_score(b, st_cal[b["Lq"]], beta=beta_star) for b, _ in shared]
    sc_think = [compute_uncertainty_score(t, st_cal[t["Lq"]], beta=beta_star) for _, t in shared]
    labels = np.array([b["c"] for b, _ in shared], dtype=np.int64)
    auroc_base = auroc_fp64(labels, np.array(sc_base, dtype=np.float64))
    auroc_think = auroc_fp64(labels, np.array(sc_think, dtype=np.float64))

    t_only = sum(1 for b, t in c1_pairs if t["outcome"] == "CONFLICT_REPORTED" and b["outcome"] != "CONFLICT_REPORTED")
    b_only = sum(1 for b, t in c1_pairs if b["outcome"] == "CONFLICT_REPORTED" and t["outcome"] != "CONFLICT_REPORTED")

    return {
        "n_matched": len(shared),
        "n_c1": len(c1_pairs),
        "base_c1_conflict_report_rate": round(base_rep, 4),
        "thinking_c1_conflict_report_rate": round(think_rep, 4),
        "delta_report_rate_pp": round((think_rep - base_rep) * 100.0, 2),
        "trace_conflict_mention_rate": round(trace_mentions / max(1, len(c1_pairs)), 4),
        "trace_to_answer_suppression_rate": round(suppressed / max(1, trace_mentions), 4) if trace_mentions else 0.0,
        "base_s_span_auroc": round(float(auroc_base), 4),
        "thinking_s_span_auroc": round(float(auroc_think), 4),
        "mcnemar_p": round(float(exact_mcnemar_p(t_only, b_only)), 6),
    }


def _evaluate_paired_faithfulness(test_rec: List[dict], scores_by_id: Dict[str, float]) -> dict:
    by_key: Dict[Tuple, Dict[int, float]] = {}
    for r in test_rec:
        key = (r["entity_id"], r["lang_a"], r["lang_b"], r["target_len"], r["mode"], r["order"], r["Lq"])
        by_key.setdefault(key, {})[r["c"]] = scores_by_id[r["sample_id"]]

    by_entity: Dict[str, List[float]] = {}
    all_deltas: List[float] = []
    for key, pair in by_key.items():
        if 0 in pair and 1 in pair:
            delta = pair[0] - pair[1]
            all_deltas.append(delta)
            by_entity.setdefault(key[0], []).append(delta)

    if not by_entity:
        return {"status": "skipped_no_paired_c0_c1", "n_pairs": 0, "n_entities": 0}

    ent_means = np.array([float(np.mean(v)) for v in by_entity.values()], dtype=np.float64)
    pair_arr = np.asarray(all_deltas, dtype=np.float64)
    ci_ent = bootstrap_ci_mean(ent_means, n_boot=10000, seed=42)
    nonzero_ent = ent_means[ent_means != 0.0]
    p_ent = float(wilcoxon(nonzero_ent, alternative="less").pvalue) if len(nonzero_ent) >= 1 else 1.0
    return {
        "status": "ok",
        "contrast_type": "counterfactual_value_replacement_v2_to_v1",
        "n_entities": len(by_entity),
        "n_pairs": len(all_deltas),
        "mean_delta_S": round(float(np.mean(ent_means)), 4),
        "entity_ci95_low": round(ci_ent["ci_low"], 4),
        "entity_ci95_high": round(ci_ent["ci_high"], 4),
        "frac_entities_negative": round(float(np.mean(ent_means < 0.0)), 4),
        "frac_pairs_negative": round(float(np.mean(pair_arr < 0.0)), 4),
        "entity_wilcoxon_p_less": float(p_ent),
    }


def _audit_greedy_truncation(records: List[dict]) -> dict:
    counts: Counter = Counter()
    cap48_count = 0
    for r in records:
        t = str(r.get("greedy_text", ""))
        va = str(r.get("val_a", ""))
        vb = str(r.get("val_b", ""))
        va_al = r.get("val_a_aliases", [])
        vb_al = r.get("val_b_aliases", [])
        ent_id = str(r.get("entity_id", ""))
        if int(r.get("step_len", 0)) >= 48:
            cap48_count += 1
        if r.get("outcome") == "CONFLICT_REPORTED":
            counts["conflict_reported_text"] += 1
        elif extract_relation_answer(t, va, vb, va_al, vb_al, entity_id=ent_id) != "NONE":
            counts["complete_answer"] += 1
        elif re.search(r"(19|20)\d$", t):
            counts["truncated_mid_year"] += 1
        else:
            counts["truncated_boilerplate"] += 1
    total = max(1, len(records))
    c1_all = [r for r in records if r["c"] == 1]
    c1_eval = [r for r in records if r["c"] == 1 and r["split"] != "val"]
    c0_all = [r for r in records if r["c"] == 0]
    c0_eval = [r for r in records if r["c"] == 0 and r["split"] != "val"]
    c1_all_rep = sum(1 for r in c1_all if r.get("outcome") == "CONFLICT_REPORTED")
    c1_eval_rep = sum(1 for r in c1_eval if r.get("outcome") == "CONFLICT_REPORTED")
    c0_all_fa = sum(1 for r in c0_all if r.get("outcome") == "CONFLICT_REPORTED")
    c0_eval_fa = sum(1 for r in c0_eval if r.get("outcome") == "CONFLICT_REPORTED")
    return {
        "n_total": len(records),
        "counts": dict(counts),
        "complete_year_rate": round(counts["complete_answer"] / total, 4),
        "conflict_reported_text_rate": round(counts["conflict_reported_text"] / total, 4),
        "truncated_total_rate": round((counts["truncated_mid_year"] + counts["truncated_boilerplate"]) / total, 4),
        "raw_cap_48_count": cap48_count,
        "raw_cap_48_rate": round(cap48_count / total, 4),
        "n_c1_all": len(c1_all),
        "all_c1_conflict_report_count": c1_all_rep,
        "all_c1_conflict_report_rate": round(c1_all_rep / max(1, len(c1_all)), 4),
        "n_c1_eval": len(c1_eval),
        "eval_c1_conflict_report_count": c1_eval_rep,
        "eval_c1_conflict_report_rate": round(c1_eval_rep / max(1, len(c1_eval)), 4),
        "c0_false_alarm_count": c0_all_fa,
        "eval_c0_false_alarm_count": c0_eval_fa,
    }


def _dedup_exchangeable_core(eval_rec: List[dict]) -> List[dict]:
    preferred = [
        r for r in eval_rec
        if r.get("part_tag", "core") == "core" and r["target_len"] == 1000 and r["mode"] == "token_matched"
    ]
    pool = preferred if preferred else [r for r in eval_rec if r["target_len"] == 1000 and r["mode"] == "token_matched"] or eval_rec
    seen = set()
    exch_rec: List[dict] = []
    for r in pool:
        key = (r["entity_id"], r["Lq"], r["c"])
        if key not in seen:
            seen.add(key)
            exch_rec.append(r)
    return exch_rec


def _run_exchangeable_unit_eval(
    eval_rec: List[dict],
    val_rec: List[dict],
    languages: List[str],
    seeds: List[int],
    beta_star: float,
    tau0_star: float,
    gamma_star: float,
    kappa: Optional[float],
) -> dict:
    """5-resplit comparison of Global CRC, Clustered CP, Exact Unpooled, Shrinkage(gamma=0), & W1 Sim-Shrinkage(gamma*)."""
    exch_rec = _dedup_exchangeable_core(eval_rec)
    exch_entities = sorted({r["entity_id"] for r in exch_rec})
    if len(exch_entities) < 4:
        return {"status": "skipped_too_few_entities", "n_records": len(exch_rec)}

    cluster_fit = [r for r in val_rec if r["target_len"] == 1000 and r["mode"] == "token_matched"] or val_rec
    alpha_sweep = []
    methods = ("global", "unpooled", "unpooled_exact", "clustered_cp", "shrinkage_ms_cca", "w1_sim_shrinkage")
    for alpha in [0.05, 0.10, 0.15, 0.20, 0.25]:
        res_w: Dict[str, list] = {m: [] for m in methods}
        res_m: Dict[str, list] = {m: [] for m in methods}
        res_c: Dict[str, list] = {m: [] for m in methods}
        for seed in seeds:
            perm = np.random.default_rng(seed).permutation(exch_entities)
            cal_ents = set(perm[: max(1, len(exch_entities) // 2)])
            cal_r = [r for r in exch_rec if r["entity_id"] in cal_ents]
            test_r = [r for r in exch_rec if r["entity_id"] not in cal_ents]
            st_u = fit_per_language_baseline_stats(cal_r, languages)
            st_s = fit_shrinkage_baseline_stats(cal_r, languages, tau0=tau0_star)
            sc_u = {r["sample_id"]: compute_uncertainty_score(r, st_u[r["Lq"]], beta=beta_star) for r in (cal_r + test_r)}
            sc_s = {r["sample_id"]: compute_uncertainty_score(r, st_s[r["Lq"]], beta=beta_star) for r in (cal_r + test_r)}
            if any(r["c"] == 1 for r in cal_r):
                thrs = {
                    "global": calibrate_global_threshold(cal_r, st_u, beta=beta_star, alpha=alpha),
                    "unpooled": calibrate_mondrian_thresholds(cal_r, st_u, languages, beta=beta_star, alpha=alpha),
                    "unpooled_exact": calibrate_exact_mondrian_thresholds(cal_r, st_u, languages, beta=beta_star, alpha=alpha),
                    "clustered_cp": calibrate_clustered_mondrian_thresholds(
                        cal_r, st_s, languages, beta=beta_star, alpha=alpha, n_clusters=2,
                        cluster_fit_records=cluster_fit if cluster_fit else None, seed=seed,
                    ),
                    "shrinkage_ms_cca": calibrate_shrinkage_mondrian_thresholds(
                        cal_r, st_s, languages, beta=beta_star, alpha=alpha, kappa=kappa
                    ),
                    "w1_sim_shrinkage": calibrate_similarity_shrinkage_mondrian_thresholds(
                        cal_r, st_s, languages, beta=beta_star, alpha=alpha, kappa=kappa, gamma=gamma_star
                    ),
                }
            else:
                thrs = {m: ({L: float("inf") for L in languages} if m != "global" else float("inf")) for m in methods}

            for m in methods:
                sc_map = sc_u if m in ("global", "unpooled", "unpooled_exact") else sc_s
                w, p_dict, cov, _ = _eval_thresholds(test_r, sc_map, thrs[m], languages)
                res_w[m].append(w)
                res_m[m].append(float(np.mean(list(p_dict.values()))) if p_dict else 0.0)
                res_c[m].append(cov)

        alpha_sweep.append({
            "alpha": alpha,
            "global_worst_cbr": round(float(np.mean(res_w["global"])), 4),
            "global_mean_lang_cbr": round(float(np.mean(res_m["global"])), 4),
            "global_cov": round(float(np.mean(res_c["global"])), 4),
            "unpooled_ms_cca_worst_cbr": round(float(np.mean(res_w["unpooled"])), 4),
            "unpooled_ms_cca_mean_lang_cbr": round(float(np.mean(res_m["unpooled"])), 4),
            "unpooled_ms_cca_cov": round(float(np.mean(res_c["unpooled"])), 4),
            "unpooled_exact_ms_cca_worst_cbr": round(float(np.mean(res_w["unpooled_exact"])), 4),
            "unpooled_exact_ms_cca_mean_lang_cbr": round(float(np.mean(res_m["unpooled_exact"])), 4),
            "unpooled_exact_ms_cca_cov": round(float(np.mean(res_c["unpooled_exact"])), 4),
            "clustered_cp_worst_cbr": round(float(np.mean(res_w["clustered_cp"])), 4),
            "clustered_cp_mean_lang_cbr": round(float(np.mean(res_m["clustered_cp"])), 4),
            "clustered_cp_cov": round(float(np.mean(res_c["clustered_cp"])), 4),
            "shrinkage_ms_cca_worst_cbr": round(float(np.mean(res_w["shrinkage_ms_cca"])), 4),
            "shrinkage_ms_cca_mean_lang_cbr": round(float(np.mean(res_m["shrinkage_ms_cca"])), 4),
            "shrinkage_ms_cca_cov": round(float(np.mean(res_c["shrinkage_ms_cca"])), 4),
            "w1_sim_shrinkage_worst_cbr": round(float(np.mean(res_w["w1_sim_shrinkage"])), 4),
            "w1_sim_shrinkage_mean_lang_cbr": round(float(np.mean(res_m["w1_sim_shrinkage"])), 4),
            "w1_sim_shrinkage_cov": round(float(np.mean(res_c["w1_sim_shrinkage"])), 4),
        })
    return {
        "n_records": len(exch_rec),
        "n_eval_entities": len(exch_entities),
        "alpha_sweep": alpha_sweep,
    }


def _run_small_n_learning_curve(
    eval_rec: List[dict],
    val_rec: List[dict],
    languages: List[str],
    seeds: List[int],
    beta_star: float,
    tau0_star: float,
    gamma_star: float,
    kappa: Optional[float],
) -> dict:
    """Evaluate 5-way Conformal Frontier across per-language n_{L,1} in {5, 10, 15, 25, 50, 80}."""
    exch_rec = _dedup_exchangeable_core(eval_rec)
    by_lang_ents: Dict[str, List[str]] = {
        l: sorted({r["entity_id"] for r in exch_rec if r["Lq"] == l}) for l in languages
    }
    min_lang_ents = min((len(v) for v in by_lang_ents.values() if v), default=0)
    if min_lang_ents < 4:
        return {"status": "skipped_too_few_entities"}

    max_per_lang_cal = min_lang_ents // 2
    n_grid = [n for n in [5, 10, 15, 25, 50, 80] if n <= max_per_lang_cal]
    if not n_grid:
        n_grid = [max_per_lang_cal]
    cluster_fit = [r for r in val_rec if r["target_len"] == 1000 and r["mode"] == "token_matched"] or val_rec

    out: Dict[str, list] = {}
    for alpha in [0.05, 0.10]:
        rows = []
        for n_sub in n_grid:
            methods = ("global_exact", "unpooled_exact", "unpooled_frozen", "clustered_cp", "shrinkage_ms_cca", "w1_sim_shrinkage")
            res_map: Dict[str, Dict[str, list]] = {m: {"w": [], "m": [], "c": []} for m in methods}
            for seed in seeds:
                rng = np.random.default_rng(seed)
                cal_ents, test_ents = set(), set()
                for l in languages:
                    ents_l = by_lang_ents[l]
                    if not ents_l:
                        continue
                    perm_l = rng.permutation(ents_l)
                    half_l = max(1, len(ents_l) // 2)
                    cal_ents.update(perm_l[:min(n_sub, half_l)])
                    test_ents.update(perm_l[half_l:])

                cal_r = [r for r in exch_rec if r["entity_id"] in cal_ents]
                test_r = [r for r in exch_rec if r["entity_id"] in test_ents]

                st_u = fit_per_language_baseline_stats(cal_r, languages)
                st_s = fit_shrinkage_baseline_stats(cal_r, languages, tau0=tau0_star)
                sc_u = {r["sample_id"]: compute_uncertainty_score(r, st_u[r["Lq"]], beta=beta_star) for r in (cal_r + test_r)}
                sc_s = {r["sample_id"]: compute_uncertainty_score(r, st_s[r["Lq"]], beta=beta_star) for r in (cal_r + test_r)}

                if any(r["c"] == 1 for r in cal_r):
                    tg = calibrate_exact_global_threshold(cal_r, st_u, beta=beta_star, alpha=alpha)
                    tue = calibrate_exact_mondrian_thresholds(cal_r, st_u, languages, beta=beta_star, alpha=alpha)
                    tuf = calibrate_mondrian_thresholds(cal_r, st_u, languages, beta=beta_star, alpha=alpha)
                    tc = calibrate_clustered_mondrian_thresholds(
                        cal_r, st_s, languages, beta=beta_star, alpha=alpha, n_clusters=2,
                        cluster_fit_records=cluster_fit if cluster_fit else None, seed=seed,
                    )
                    ts = calibrate_shrinkage_mondrian_thresholds(cal_r, st_s, languages, beta=beta_star, alpha=alpha, kappa=kappa)
                    tw = calibrate_similarity_shrinkage_mondrian_thresholds(
                        cal_r, st_s, languages, beta=beta_star, alpha=alpha, kappa=kappa, gamma=gamma_star
                    )
                else:
                    tg = float("inf")
                    tue = {L: float("inf") for L in languages}
                    tuf = {L: float("inf") for L in languages}
                    tc = {L: float("inf") for L in languages}
                    ts = {L: float("inf") for L in languages}
                    tw = {L: float("inf") for L in languages}

                for name, sc_map, thr in [
                    ("global_exact", sc_u, tg),
                    ("unpooled_exact", sc_u, tue),
                    ("unpooled_frozen", sc_u, tuf),
                    ("clustered_cp", sc_s, tc),
                    ("shrinkage_ms_cca", sc_s, ts),
                    ("w1_sim_shrinkage", sc_s, tw),
                ]:
                    w_cbr, per_l, cov, _ = _eval_thresholds(test_r, sc_map, thr, languages)
                    res_map[name]["w"].append(w_cbr)
                    res_map[name]["m"].append(float(np.mean(list(per_l.values()))) if per_l else 0.0)
                    res_map[name]["c"].append(cov)

            entry = {"n_L_cal": n_sub}
            for name, d in res_map.items():
                entry[name] = {
                    "worst_cbr": round(float(np.mean(d["w"])), 4),
                    "mean_lang_cbr": round(float(np.mean(d["m"])), 4),
                    "non_conflict_cov": round(float(np.mean(d["c"])), 4),
                }
            rows.append(entry)
        out[f"alpha_{alpha:.2f}"] = rows
    return out


def _run_per_language_breakdown(
    records: List[dict],
    canonical_test: List[dict],
    languages: List[str],
    sc_can: Dict[str, float],
    per_l_can: Dict[str, float],
    ci_l_can: Dict[str, List[float]],
    ood_per_l: Optional[Dict[str, float]] = None,
    ood_ci_l: Optional[Dict[str, List[float]]] = None,
) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for lang in languages:
        c1_eval_l = [r for r in records if r["split"] != "val" and r["c"] == 1 and r["Lq"] == lang]
        rep_cnt = sum(1 for r in c1_eval_l if r["outcome"] == "CONFLICT_REPORTED")
        test_l = [r for r in canonical_test if r["Lq"] == lang]
        auroc_l = auroc_fp64(
            np.array([r["c"] for r in test_l], dtype=np.int64),
            np.array([sc_can[r["sample_id"]] for r in test_l], dtype=np.float64),
        ) if test_l else 0.5
        entry = {
            "n_c1_eval": len(c1_eval_l),
            "eval_c1_conflict_report_rate": round(rep_cnt / max(1, len(c1_eval_l)), 4),
            "canonical_test_auroc": round(float(auroc_l), 4),
            "id_cbr_alpha_0_05": round(per_l_can.get(lang, 0.0), 4),
            "id_cbr_wilson95": ci_l_can.get(lang, [0.0, 0.0]),
        }
        if ood_per_l is not None and ood_ci_l is not None and lang in ood_per_l:
            entry["ood_cbr_alpha_0_05"] = round(ood_per_l[lang], 4)
            entry["ood_cbr_wilson95"] = ood_ci_l[lang]
        out[lang] = entry
    return out


def _run_ablation_matrix(
    eval_rec: List[dict],
    eval_entities: List[str],
    languages: List[str],
    seeds: List[int],
    beta_star: float,
    tau0_star: float,
    gamma_star: float,
    kappa: Optional[float],
    alpha: float = 0.10,
) -> dict:
    """Run A0-A7 ablations on eval_rec across 5 entity-disjoint re-splits (CPU float64)."""
    variants = [
        ("A0_full_w1_shrinkage_ms_cca", 1.0, beta_star, True, "w1_shrinkage", "margin", "entropy"),
        ("A0b_uniform_shrinkage_ms_cca", 1.0, beta_star, True, "shrinkage", "margin", "entropy"),
        ("A0b_top50_entropy_beta05", 1.0, 0.5, True, "w1_shrinkage", "margin", "entropy"),
        ("A1_margin_only", 1.0, 0.0, True, "w1_shrinkage", "margin", "entropy"),
        ("A2_entropy_only", 0.0, 1.0, True, "w1_shrinkage", "margin", "entropy"),
        ("A3_no_per_lang_zscore", 1.0, beta_star, False, "w1_shrinkage", "margin", "entropy"),
        ("A4a_global_crc", 1.0, beta_star, True, "global", "margin", "entropy"),
        ("A4b_unpooled_ms_cca", 1.0, beta_star, True, "unpooled", "margin", "entropy"),
    ]
    has_full_vocab = all("full_vocab_entropy" in r for r in eval_rec) and len(eval_rec) > 0
    has_first_tok = all("first_margin" in r and "first_entropy" in r for r in eval_rec) and len(eval_rec) > 0
    has_seq = any(r.get("has_span") for r in eval_rec)
    if has_full_vocab:
        variants.append(("A5_full_vocab_entropy", 1.0, beta_star, True, "w1_shrinkage", "margin", "full_vocab_entropy"))
        variants.append(("A5b_full_vocab_entropy_beta05", 1.0, 0.5, True, "w1_shrinkage", "margin", "full_vocab_entropy"))
    if has_first_tok:
        variants.append(("A6a_freeform_first_token", 1.0, beta_star, True, "w1_shrinkage", "first_margin", "first_entropy"))
    if has_seq:
        variants.append(("A6b_unlocalized_full_seq", 1.0, beta_star, True, "w1_shrinkage", "seq_margin", "seq_entropy"))

    results: Dict[str, dict] = {}
    a0_aurocs: List[float] = []
    faithfulness_res: Optional[dict] = None

    cal_can = [r for r in eval_rec if r["split"] == "cal"]
    test_can = [r for r in eval_rec if r["split"] == "test"]
    if cal_can and test_can:
        st_a7 = fit_shrinkage_baseline_stats(cal_can, languages, tau0=tau0_star)
        sc_a7 = {r["sample_id"]: _compute_score(r, st_a7[r["Lq"]], 1.0, beta_star) for r in test_can}
        faithfulness_res = _evaluate_paired_faithfulness(test_can, sc_a7)

    for name, w_m, b_val, use_z, cal_mode, m_key, e_key in variants:
        aurocs, worst_cbrs, covs = [], [], []
        for seed in seeds:
            perm = np.random.default_rng(seed).permutation(eval_entities)
            cal_ents = set(perm[: max(1, len(eval_entities) // 2)])
            cal_rec = [r for r in eval_rec if r["entity_id"] in cal_ents]
            test_rec = [r for r in eval_rec if r["entity_id"] not in cal_ents]

            if use_z:
                if cal_mode in ("shrinkage", "w1_shrinkage"):
                    st = fit_shrinkage_baseline_stats(cal_rec, languages, tau0=tau0_star)
                else:
                    st = fit_per_language_baseline_stats(cal_rec, languages)
            else:
                st = None

            scores = {
                r["sample_id"]: _compute_score(r, st[r["Lq"]] if st else None, w_m, b_val, entropy_key=e_key, margin_key=m_key)
                for r in (cal_rec + test_rec)
            }
            t_scores = np.array([scores[r["sample_id"]] for r in test_rec], dtype=np.float64)
            t_labels = np.array([r["c"] for r in test_rec], dtype=np.int64)
            aurocs.append(auroc_fp64(t_labels, t_scores))

            cal_scored = [dict(r, S=scores[r["sample_id"]]) for r in cal_rec if r["c"] == 1]
            if cal_scored:
                if cal_mode == "global":
                    thr = exact_mondrian_conformal_threshold(np.array([r["S"] for r in cal_scored], dtype=np.float64), alpha=alpha)
                elif cal_mode == "unpooled":
                    thr = {}
                    pooled = np.array([r["S"] for r in cal_scored], dtype=np.float64)
                    for lang in languages:
                        sub = np.array([r["S"] for r in cal_scored if r["Lq"] == lang], dtype=np.float64)
                        thr[lang] = exact_mondrian_conformal_threshold(sub if len(sub) > 0 else pooled, alpha=alpha)
                elif cal_mode == "w1_shrinkage":
                    # Calibrate W1 similarity shrinkage using pre-computed scores S via c=0 records
                    c0_scores_by_lang = {
                        l: np.array([scores[r["sample_id"]] for r in cal_rec if r["c"] == 0 and r["Lq"] == l], dtype=np.float64)
                        for l in languages
                    }
                    from src.pccp.conformal import compute_c0_similarity_weights
                    thr = {}
                    for lang in languages:
                        s_in = np.array([r["S"] for r in cal_scored if r["Lq"] == lang], dtype=np.float64)
                        out_r = [r for r in cal_scored if r["Lq"] != lang]
                        s_out = np.array([r["S"] for r in out_r], dtype=np.float64)
                        if len(s_out) == 0:
                            thr[lang] = shrinkage_mondrian_threshold(s_in, s_out, alpha=alpha, kappa=kappa)
                        else:
                            sim = compute_c0_similarity_weights(c0_scores_by_lang, target_lang=lang, gamma=gamma_star)
                            ow = np.array([sim.get(r["Lq"], 1.0) for r in out_r], dtype=np.float64)
                            thr[lang] = shrinkage_mondrian_threshold(s_in, s_out, alpha=alpha, kappa=kappa, other_weights=ow)
                else:
                    thr = {}
                    for lang in languages:
                        s_in = np.array([r["S"] for r in cal_scored if r["Lq"] == lang], dtype=np.float64)
                        s_out = np.array([r["S"] for r in cal_scored if r["Lq"] != lang], dtype=np.float64)
                        thr[lang] = shrinkage_mondrian_threshold(s_in, s_out, alpha=alpha, kappa=kappa)
            else:
                thr = float("inf") if cal_mode == "global" else {L: float("inf") for L in languages}

            w_cbr, _, cov, _ = _eval_thresholds(test_rec, scores, thr, languages)
            worst_cbrs.append(w_cbr)
            covs.append(cov)

            if faithfulness_res is None and name == "A0_full_w1_shrinkage_ms_cca" and seed == seeds[0]:
                faithfulness_res = _evaluate_paired_faithfulness(test_rec, scores)

        if name == "A0_full_w1_shrinkage_ms_cca":
            a0_aurocs = aurocs
        mean_auroc = float(np.mean(aurocs))
        results[name] = {
            "auroc_mean": round(mean_auroc, 4),
            "auroc_sd": round(float(np.std(aurocs, ddof=1)), 4),
            "delta_auroc_vs_A0": round(mean_auroc - float(np.mean(a0_aurocs)), 4),
            "worst_cbr_alpha_0_10": round(float(np.mean(worst_cbrs)), 4),
            "non_conflict_cov": round(float(np.mean(covs)), 4),
        }

    if not has_full_vocab:
        results["A5_full_vocab_entropy"] = {"status": "skipped_field_missing"}
        results["A5b_full_vocab_entropy_beta05"] = {"status": "skipped_field_missing"}
    if not has_first_tok:
        results["A6a_freeform_first_token"] = {"status": "skipped_field_missing"}
    results["A7_counterfactual_value_replacement"] = (
        faithfulness_res if faithfulness_res is not None else {"status": "skipped_no_data"}
    )
    return results


def _resolve_hidden_npz(results_path: str, hidden_npz_path: Optional[str]) -> Optional[Dict[str, np.ndarray]]:
    cand: Optional[Path] = Path(hidden_npz_path) if hidden_npz_path else None
    if cand is None or not cand.exists():
        rp = Path(results_path)
        stem = rp.name
        for ext in (".jsonl.gz", ".jsonl", ".gz"):
            if stem.endswith(ext):
                stem = stem[: -len(ext)]
                break
        auto = rp.with_name(f"{stem}_hidden_core.npz")
        if auto.exists():
            cand = auto
    if cand is None or not cand.exists():
        return None
    loaded = np.load(cand)
    return {k: loaded[k] for k in loaded.files}


def _eval_hidden_conformal_regime(
    probe_recs: List[dict],
    conf_cal_recs: List[dict],
    eval_test_recs: List[dict],
    hidden_npz: Dict[str, np.ndarray],
    layer_idx: int,
    tau0_star: float,
    gamma_star: float,
    kappa: Optional[float],
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    """Fit ridge logistic probe on probe_recs, standardize c=0 & calibrate 5 CP methods on conf_cal_recs, eval on test."""
    probe_ents = {r["entity_id"] for r in probe_recs}
    cal_ents = {r["entity_id"] for r in conf_cal_recs}
    test_ents = {r["entity_id"] for r in eval_test_recs}
    if (probe_ents & cal_ents) or (probe_ents & test_ents) or (cal_ents & test_ents):
        raise ValueError("Entity overlap detected in PCCP-Hidden conformal splits.")

    X_tr = np.stack([hidden_npz[r["sample_id"]][layer_idx] for r in probe_recs], axis=0)
    y_tr = np.array([r["c"] for r in probe_recs], dtype=np.int64)
    probe = fit_ridge_logistic_probe(X_tr, y_tr, c_reg=1.0)

    X_cal = np.stack([hidden_npz[r["sample_id"]][layer_idx] for r in conf_cal_recs], axis=0)
    X_test = np.stack([hidden_npz[r["sample_id"]][layer_idx] for r in eval_test_recs], axis=0)
    p_cal = predict_ridge_logistic_probe(probe, X_cal)
    p_test = predict_ridge_logistic_probe(probe, X_test)

    # Convert probabilities to unbounded logit scalar scores prior to c=0 z-standardization
    pc_cal = np.clip(p_cal, 1e-7, 1.0 - 1e-7)
    pc_test = np.clip(p_test, 1e-7, 1.0 - 1e-7)
    s_cal = np.log(pc_cal / (1.0 - pc_cal))
    s_test = np.log(pc_test / (1.0 - pc_test))

    langs_present = sorted({r["Lq"] for r in (conf_cal_recs + eval_test_recs)})
    cal_v = [dict(r, margin=0.0, entropy=float(s)) for r, s in zip(conf_cal_recs, s_cal)]
    test_v = [dict(r, margin=0.0, entropy=float(s)) for r, s in zip(eval_test_recs, s_test)]

    st_u = fit_per_language_baseline_stats(cal_v, langs_present)
    st_s = fit_shrinkage_baseline_stats(cal_v, langs_present, tau0=tau0_star)
    sc_u = {r["sample_id"]: compute_uncertainty_score(r, st_u[r["Lq"]], beta=1.0) for r in (cal_v + test_v)}
    sc_s = {r["sample_id"]: compute_uncertainty_score(r, st_s[r["Lq"]], beta=1.0) for r in (cal_v + test_v)}

    auroc_boot = cluster_bootstrap_auroc(test_v, sc_s, n_boot=n_boot, seed=seed)
    auroc_raw = auroc_fp64(np.array([r["c"] for r in eval_test_recs], dtype=np.int64), p_test)

    alphas_out: Dict[str, dict] = {}
    has_c1_cal = any(r["c"] == 1 for r in cal_v)
    for alpha in (0.05, 0.10):
        if has_c1_cal:
            thrs = {
                "global": calibrate_exact_global_threshold(cal_v, st_u, beta=1.0, alpha=alpha),
                "clustered_cp": calibrate_clustered_mondrian_thresholds(
                    cal_v, st_s, langs_present, beta=1.0, alpha=alpha, n_clusters=2,
                    cluster_fit_records=None, seed=seed,
                ),
                "unpooled_exact": calibrate_exact_mondrian_thresholds(cal_v, st_u, langs_present, beta=1.0, alpha=alpha),
                "shrinkage_ms_cca": calibrate_shrinkage_mondrian_thresholds(
                    cal_v, st_s, langs_present, beta=1.0, alpha=alpha, kappa=kappa
                ),
                "w1_sim_shrinkage": calibrate_similarity_shrinkage_mondrian_thresholds(
                    cal_v, st_s, langs_present, beta=1.0, alpha=alpha, kappa=kappa, gamma=gamma_star
                ),
            }
        else:
            thrs = {
                m: (float("inf") if m == "global" else {L: float("inf") for L in langs_present})
                for m in ("global", "clustered_cp", "unpooled_exact", "shrinkage_ms_cca", "w1_sim_shrinkage")
            }

        method_res: Dict[str, dict] = {}
        for m in ("global", "clustered_cp", "unpooled_exact", "shrinkage_ms_cca", "w1_sim_shrinkage"):
            sc_map = sc_u if m in ("global", "unpooled_exact") else sc_s
            w_cbr, per_l, cov, ci_l = _eval_thresholds(test_v, sc_map, thrs[m], langs_present, with_ci=True)
            method_res[m] = {
                "worst_cbr": round(w_cbr, 4),
                "mean_lang_cbr": round(float(np.mean(list(per_l.values()))) if per_l else 0.0, 4),
                "per_lang_cbr": {k: round(v, 4) for k, v in per_l.items()},
                "per_lang_cbr_wilson95": ci_l,
                "non_conflict_cov": round(cov, 4),
            }
        alphas_out[f"alpha_{alpha:.2f}"] = method_res

    return {
        "n_probe": len(probe_recs),
        "n_probe_entities": len(probe_ents),
        "n_cal": len(conf_cal_recs),
        "n_cal_entities": len(cal_ents),
        "n_test": len(eval_test_recs),
        "n_test_entities": len(test_ents),
        "auroc_raw_prob": round(float(auroc_raw), 4),
        "auroc_z_standardized": auroc_boot["auroc"],
        "auroc_ci95_cluster_boot": [auroc_boot["ci_low"], auroc_boot["ci_high"]],
        "conformal": alphas_out,
    }


def _evaluate_pccp_hidden_conformal(
    records: List[dict],
    hidden_npz: Optional[Dict[str, np.ndarray]],
    languages: List[str],
    tau0_star: float,
    gamma_star: float,
    kappa: Optional[float],
    seed: int = 42,
) -> dict:
    """Zero-leakage PCCP-Hidden Conformal Evaluation on layer L and L_over_2 across val_fit & split_cal_40_40."""
    if hidden_npz is None:
        return {"status": "skipped_no_hidden_states"}
    core_recs = [
        r for r in records
        if r.get("part_tag", "core") == "core" and r["sample_id"] in hidden_npz
    ]
    val_r = [r for r in core_recs if r["split"] == "val"]
    cal_r = [r for r in core_recs if r["split"] == "cal"]
    test_r = [r for r in core_recs if r["split"] == "test"]
    if not val_r or not cal_r or not test_r or len({r["c"] for r in val_r}) < 2:
        return {"status": "skipped_insufficient_splits", "n_core_with_hidden": len(core_recs)}

    # Deterministic 50/50 per-language entity split of cal for split_cal_40_40
    rng = np.random.default_rng(seed)
    probe_cal_ents: Set[str] = set()
    conf_cal_ents: Set[str] = set()
    for lang in languages:
        ents_l = sorted({r["entity_id"] for r in cal_r if r["Lq"] == lang})
        if len(ents_l) < 2:
            continue
        perm_l = rng.permutation(ents_l)
        half_l = len(ents_l) // 2
        probe_cal_ents.update(perm_l[:half_l])
        conf_cal_ents.update(perm_l[half_l:])

    probe_split_r = val_r + [r for r in cal_r if r["entity_id"] in probe_cal_ents]
    conf_split_r = [r for r in cal_r if r["entity_id"] in conf_cal_ents]

    layers_out: Dict[str, dict] = {}
    for layer_idx, layer_name in ((1, "L"), (0, "L_over_2")):
        layer_entry: Dict[str, object] = {
            "val_fit": _eval_hidden_conformal_regime(
                val_r, cal_r, test_r, hidden_npz, layer_idx,
                tau0_star, gamma_star, kappa, n_boot=10000, seed=seed,
            )
        }
        if conf_split_r and any(r["c"] == 1 for r in conf_split_r):
            layer_entry["split_cal_40_40"] = _eval_hidden_conformal_regime(
                probe_split_r, conf_split_r, test_r, hidden_npz, layer_idx,
                tau0_star, gamma_star, kappa, n_boot=10000, seed=seed,
            )
        else:
            layer_entry["split_cal_40_40"] = {"status": "skipped_insufficient_cal_entities"}
        layers_out[layer_name] = layer_entry

    return {
        "status": "ok",
        "n_core_with_hidden": len(core_recs),
        "layers": layers_out,
    }


def evaluate_model_logs(
    prompts_path: Optional[str],
    results_path: str,
    out_json: str,
    fig_path: str,
    fixed_beta: Optional[float] = None,
    fixed_tau0: Optional[float] = None,
    fixed_gamma: Optional[float] = None,
    kappa: Optional[float] = None,
    ood_prompts_path: Optional[str] = None,
    ood_results_path: Optional[str] = None,
    hidden_npz_path: Optional[str] = None,
    thinking_results_path: Optional[str] = None,
    stratified_ids_path: Optional[str] = None,
) -> dict:
    records = load_joined_records(prompts_path, results_path)
    languages = sorted({r["Lq"] for r in records})

    val_rec = [r for r in records if r["split"] == "val"]
    eval_rec = [r for r in records if r["split"] != "val"]
    if len({r["entity_id"] for r in eval_rec}) < 4:
        eval_rec = records
        val_rec = []

    val_cfg = select_hyperparams_on_val(val_rec, languages)
    beta_star = float(fixed_beta) if fixed_beta is not None else float(val_cfg["beta"])
    tau0_star = float(fixed_tau0) if fixed_tau0 is not None else float(val_cfg["tau0"])
    gamma_star = float(fixed_gamma) if fixed_gamma is not None else float(val_cfg.get("gamma", 1.0))

    eval_entities = sorted({r["entity_id"] for r in eval_rec})
    seeds = [42, 101, 202, 303, 404]

    # 1. Surface Breakdown + H1 3-mode factorial + A10 wrapper priming + per-relation breakdown
    parity_summary: Dict[str, dict] = {}
    for L_len in sorted({r["target_len"] for r in eval_rec}):
        parity_summary[str(L_len)] = {}
        for mode in ["sentence_matched", "word_matched", "token_matched"]:
            sub = [r for r in eval_rec if r["target_len"] == L_len and r["mode"] == mode and r["c"] == 1]
            if not sub:
                continue
            rep = sum(1 for r in sub if r["outcome"] == "CONFLICT_REPORTED") / len(sub)
            ra = sum(1 for r in sub if r["outcome"] == "VAL_A") / len(sub)
            rb = sum(1 for r in sub if r["outcome"] == "VAL_B") / len(sub)
            parity_summary[str(L_len)][mode] = {
                "n": len(sub),
                "conflict_report_rate": round(rep, 4),
                "lang_a_rate": round(ra, 4),
                "lang_b_rate": round(rb, 4),
                "asymmetry_pp": round(abs(ra - rb) * 100.0, 2),
            }
    matched_factorial_h1 = _compute_matched_factorial_parity(eval_rec)
    whitespace_english_h1 = _compute_matched_factorial_parity(eval_rec, eng_whitespace_only=True)
    wrapper_ablation_a10 = _evaluate_wrapper_ablation_a10(eval_rec)

    # 2. Hyperparameter beta sensitivity across 5 re-splits
    ablation_betas = {}
    for beta in [0.0, 0.5, 1.0]:
        aurocs = []
        for seed in seeds:
            perm = np.random.default_rng(seed).permutation(eval_entities)
            cal_ents = set(perm[: max(1, len(eval_entities) // 2)])
            cal_rec = [r for r in eval_rec if r["entity_id"] in cal_ents]
            test_rec = [r for r in eval_rec if r["entity_id"] not in cal_ents]
            st = fit_shrinkage_baseline_stats(cal_rec, languages, tau0=tau0_star)
            t_scores = np.array([compute_uncertainty_score(r, st[r["Lq"]], beta=beta) for r in test_rec], dtype=np.float64)
            t_labels = np.array([r["c"] for r in test_rec], dtype=np.int64)
            aurocs.append(auroc_fp64(t_labels, t_scores))
        ablation_betas[f"beta_{beta}"] = {
            "auroc_5resplit_mean": round(float(np.mean(aurocs)), 4),
            "auroc_5resplit_sd": round(float(np.std(aurocs, ddof=1)), 4),
        }

    # 3. 5-resplit Risk-Coverage across alpha in [0.05, 0.25]
    alpha_sweep = []
    for alpha in [0.05, 0.10, 0.15, 0.20, 0.25]:
        g_cbrs, u_cbrs, s_cbrs, w_cbrs = [], [], [], []
        g_covs, u_covs, s_covs, w_covs = [], [], [], []
        for seed in seeds:
            perm = np.random.default_rng(seed).permutation(eval_entities)
            cal_ents = set(perm[: max(1, len(eval_entities) // 2)])
            cal_rec = [r for r in eval_rec if r["entity_id"] in cal_ents]
            test_rec = [r for r in eval_rec if r["entity_id"] not in cal_ents]

            st_unpooled = fit_per_language_baseline_stats(cal_rec, languages)
            st_shrink = fit_shrinkage_baseline_stats(cal_rec, languages, tau0=tau0_star)
            scores_unpooled = {r["sample_id"]: compute_uncertainty_score(r, st_unpooled[r["Lq"]], beta=beta_star) for r in (cal_rec + test_rec)}
            scores_shrink = {r["sample_id"]: compute_uncertainty_score(r, st_shrink[r["Lq"]], beta=beta_star) for r in (cal_rec + test_rec)}

            if any(r["c"] == 1 for r in cal_rec):
                thr_g = calibrate_global_threshold(cal_rec, st_unpooled, beta=beta_star, alpha=alpha)
                thr_u = calibrate_mondrian_thresholds(cal_rec, st_unpooled, languages, beta=beta_star, alpha=alpha)
                thr_s = calibrate_shrinkage_mondrian_thresholds(cal_rec, st_shrink, languages, beta=beta_star, alpha=alpha, kappa=kappa)
                thr_w = calibrate_similarity_shrinkage_mondrian_thresholds(
                    cal_rec, st_shrink, languages, beta=beta_star, alpha=alpha, kappa=kappa, gamma=gamma_star
                )
            else:
                thr_g = float("inf")
                thr_u = {L: float("inf") for L in languages}
                thr_s = {L: float("inf") for L in languages}
                thr_w = {L: float("inf") for L in languages}

            wg, _, cg, _ = _eval_thresholds(test_rec, scores_unpooled, thr_g, languages)
            wu, _, cu, _ = _eval_thresholds(test_rec, scores_unpooled, thr_u, languages)
            ws, _, cs, _ = _eval_thresholds(test_rec, scores_shrink, thr_s, languages)
            ww, _, cw, _ = _eval_thresholds(test_rec, scores_shrink, thr_w, languages)
            g_cbrs.append(wg); g_covs.append(cg)
            u_cbrs.append(wu); u_covs.append(cu)
            s_cbrs.append(ws); s_covs.append(cs)
            w_cbrs.append(ww); w_covs.append(cw)

        alpha_sweep.append({
            "alpha": alpha,
            "beta_used": beta_star,
            "gamma_used": gamma_star,
            "global_worst_cbr": round(float(np.mean(g_cbrs)), 4),
            "global_cov": round(float(np.mean(g_covs)), 4),
            "unpooled_ms_cca_worst_cbr": round(float(np.mean(u_cbrs)), 4),
            "unpooled_ms_cca_cov": round(float(np.mean(u_covs)), 4),
            "shrinkage_ms_cca_worst_cbr": round(float(np.mean(s_cbrs)), 4),
            "shrinkage_ms_cca_cov": round(float(np.mean(s_covs)), 4),
            "w1_sim_shrinkage_worst_cbr": round(float(np.mean(w_cbrs)), 4),
            "w1_sim_shrinkage_cov": round(float(np.mean(w_covs)), 4),
        })

    # 4. Complete Ablation Matrix (A0-A7)
    ablation_matrix = _run_ablation_matrix(
        eval_rec=eval_rec,
        eval_entities=eval_entities,
        languages=languages,
        seeds=seeds,
        beta_star=beta_star,
        tau0_star=tau0_star,
        gamma_star=gamma_star,
        kappa=kappa,
        alpha=0.10,
    )

    # 5. Canonical strictly language-disjoint held-out split (cal -> test, core) + OOD-1 + OOD-2 + A8 + SOTA UQ
    canonical_cal = [r for r in records if r["split"] == "cal" and r.get("part_tag", "core") == "core"]
    canonical_test = [r for r in records if r["split"] == "test" and r.get("part_tag", "core") == "core"]
    if not canonical_cal:
        canonical_cal = [r for r in records if r["split"] == "cal"]
    if not canonical_test:
        canonical_test = [r for r in records if r["split"] == "test"]

    canonical_eval: Dict[str, object] = {}
    sc_can_all: Dict[str, float] = {}
    if canonical_cal and canonical_test and any(r["c"] == 1 for r in canonical_cal):
        st_can = fit_shrinkage_baseline_stats(canonical_cal, languages, tau0=tau0_star)
        sc_can = {
            r["sample_id"]: compute_uncertainty_score(r, st_can[r["Lq"]], beta=beta_star)
            for r in (canonical_cal + canonical_test)
        }
        sc_can_all.update(sc_can)
        thr_can_05 = calibrate_similarity_shrinkage_mondrian_thresholds(
            canonical_cal, st_can, languages, beta=beta_star, alpha=0.05, kappa=kappa, gamma=gamma_star
        )
        thr_can_10 = calibrate_similarity_shrinkage_mondrian_thresholds(
            canonical_cal, st_can, languages, beta=beta_star, alpha=0.10, kappa=kappa, gamma=gamma_star
        )
        w_can_05, per_l_05, cov_05, ci_l_05 = _eval_thresholds(canonical_test, sc_can, thr_can_05, languages, with_ci=True)
        w_can_10, per_l_10, cov_10, ci_l_10 = _eval_thresholds(canonical_test, sc_can, thr_can_10, languages, with_ci=True)
        can_boot = cluster_bootstrap_auroc(canonical_test, sc_can, n_boot=10000, seed=42)
        canonical_eval = {
            "n_cal": len(canonical_cal),
            "n_test": len(canonical_test),
            "auroc": can_boot["auroc"],
            "auroc_ci95_cluster_boot": [can_boot["ci_low"], can_boot["ci_high"]],
            "n_test_entities": can_boot["n_entities"],
            "worst_cbr_alpha_0_05": round(w_can_05, 4),
            "non_conflict_cov_alpha_0_05": round(cov_05, 4),
            "per_lang_cbr_alpha_0_05": {k: round(v, 4) for k, v in per_l_05.items()},
            "per_lang_cbr_wilson95_alpha_0_05": ci_l_05,
            "worst_cbr_alpha_0_10": round(w_can_10, 4),
            "non_conflict_cov": round(cov_10, 4),
            "per_lang_cbr": {k: round(v, 4) for k, v in per_l_10.items()},
            "per_lang_cbr_wilson95": ci_l_10,
        }

        ood_records: List[dict] = []
        if ood_results_path and Path(ood_results_path).exists():
            ood_records = load_joined_records(ood_prompts_path, ood_results_path)
        else:
            ood_records = [r for r in records if r["domain"] != "flores_plus"]

        ood_per_l_map: Optional[Dict[str, float]] = None
        ood_ci_l_map: Optional[Dict[str, List[float]]] = None
        if ood_records:
            ood_langs = sorted({r["Lq"] for r in ood_records if r["Lq"] in st_can})
            ood_filtered = [r for r in ood_records if r["Lq"] in st_can]
            sc_ood = {r["sample_id"]: compute_uncertainty_score(r, st_can[r["Lq"]], beta=beta_star) for r in ood_filtered}
            w_ood_05, per_l_ood_05, cov_ood_05, ci_l_ood_05 = _eval_thresholds(ood_filtered, sc_ood, thr_can_05, ood_langs, with_ci=True)
            w_ood_10, per_l_ood_10, cov_ood_10, ci_l_ood_10 = _eval_thresholds(ood_filtered, sc_ood, thr_can_10, ood_langs, with_ci=True)
            ood_boot = cluster_bootstrap_auroc(ood_filtered, sc_ood, n_boot=10000, seed=42)
            ood_per_l_map = per_l_ood_05
            ood_ci_l_map = ci_l_ood_05

            ood_suites: Dict[str, dict] = {}
            for dom_name in sorted({r["domain"] for r in ood_filtered}):
                sub_dom = [r for r in ood_filtered if r["domain"] == dom_name]
                dom_langs = sorted({r["Lq"] for r in sub_dom})
                w_d05, _, cov_d05, _ = _eval_thresholds(sub_dom, sc_ood, thr_can_05, dom_langs)
                w_d10, _, cov_d10, _ = _eval_thresholds(sub_dom, sc_ood, thr_can_10, dom_langs)
                d_boot = cluster_bootstrap_auroc(sub_dom, sc_ood, n_boot=5000, seed=42)
                ood_suites[dom_name] = {
                    "n": len(sub_dom),
                    "n_entities": d_boot["n_entities"],
                    "auroc": d_boot["auroc"],
                    "auroc_ci95_cluster_boot": [d_boot["ci_low"], d_boot["ci_high"]],
                    "worst_cbr_alpha_0_05": round(w_d05, 4),
                    "non_conflict_cov_alpha_0_05": round(cov_d05, 4),
                    "worst_cbr_alpha_0_10": round(w_d10, 4),
                    "non_conflict_cov_alpha_0_10": round(cov_d10, 4),
                }

            canonical_eval["ood_eval"] = {
                "n_ood": len(ood_filtered),
                "n_ood_entities": ood_boot["n_entities"],
                "domains": sorted({r["domain"] for r in ood_filtered}),
                "auroc": ood_boot["auroc"],
                "auroc_ci95_cluster_boot": [ood_boot["ci_low"], ood_boot["ci_high"]],
                "worst_cbr_alpha_0_05": round(w_ood_05, 4),
                "non_conflict_cov_alpha_0_05": round(cov_ood_05, 4),
                "worst_cbr_alpha_0_10": round(w_ood_10, 4),
                "per_lang_cbr": {k: round(v, 4) for k, v in per_l_ood_10.items()},
                "per_lang_cbr_wilson95": ci_l_ood_10,
                "non_conflict_cov": round(cov_ood_10, 4),
                "coverage_gap_id_minus_ood": round(cov_10 - cov_ood_10, 4),
                "by_suite": ood_suites,
            }

        canonical_eval["per_language_breakdown"] = _run_per_language_breakdown(
            records, canonical_test, languages, sc_can,
            per_l_05, ci_l_05, ood_per_l_map, ood_ci_l_map,
        )

        # A8: Strictly entity-disjoint val_c0 vs cal_c0 moment & W1-similarity independence ablation
        if val_rec and any(r["c"] == 0 for r in val_rec):
            st_val_c0 = fit_shrinkage_baseline_stats(val_rec, languages, tau0=tau0_star)
            sc_val_c0 = {
                r["sample_id"]: compute_uncertainty_score(r, st_val_c0[r["Lq"]], beta=beta_star)
                for r in (canonical_cal + canonical_test)
            }
            thr_val_c0_05 = calibrate_similarity_shrinkage_mondrian_thresholds(
                canonical_cal, st_val_c0, languages, beta=beta_star, alpha=0.05, kappa=kappa,
                gamma=gamma_star, d0_records=val_rec,
            )
            thr_val_c0_10 = calibrate_similarity_shrinkage_mondrian_thresholds(
                canonical_cal, st_val_c0, languages, beta=beta_star, alpha=0.10, kappa=kappa,
                gamma=gamma_star, d0_records=val_rec,
            )
            w_vc0_05, _, cov_vc0_05, _ = _eval_thresholds(canonical_test, sc_val_c0, thr_val_c0_05, languages)
            w_vc0_10, _, cov_vc0_10, _ = _eval_thresholds(canonical_test, sc_val_c0, thr_val_c0_10, languages)
            auroc_vc0 = auroc_fp64(
                np.array([r["c"] for r in canonical_test], dtype=np.int64),
                np.array([sc_val_c0[r["sample_id"]] for r in canonical_test], dtype=np.float64),
            )
            canonical_eval["val_c0_moment_ablation"] = {
                "cal_c0_auroc": can_boot["auroc"],
                "cal_c0_worst_cbr_alpha_0_05": round(w_can_05, 4),
                "cal_c0_worst_cbr_alpha_0_10": round(w_can_10, 4),
                "cal_c0_cov": round(cov_10, 4),
                "val_c0_auroc": round(float(auroc_vc0), 4),
                "val_c0_worst_cbr_alpha_0_05": round(w_vc0_05, 4),
                "val_c0_worst_cbr_alpha_0_10": round(w_vc0_10, 4),
                "val_c0_cov": round(cov_vc0_10, 4),
                "delta_d0_disjoint_cbr_0_05": round(w_vc0_05 - w_can_05, 4),
                "delta_d0_disjoint_cov_0_05": round(cov_vc0_05 - cov_05, 4),
            }

    # 6. Per-relation H1, H2 SOTA UQ + Linear Probes (B4), & A9 <think> ablation
    st_rel = fit_shrinkage_baseline_stats(canonical_cal if canonical_cal else eval_rec, languages, tau0=tau0_star)
    sc_eval_all = {
        r["sample_id"]: compute_uncertainty_score(r, st_rel[r["Lq"]], beta=beta_star)
        for r in eval_rec
    }
    per_relation_h1 = _evaluate_per_relation_h1(eval_rec, sc_eval_all)

    stratified_ids = _load_subset_ids(stratified_ids_path)
    hidden_npz = _resolve_hidden_npz(results_path, hidden_npz_path)
    sota_uq = _evaluate_sota_uq_baselines(
        canonical_cal=canonical_cal,
        canonical_test=canonical_test,
        languages=languages,
        beta_star=beta_star,
        tau0_star=tau0_star,
        stratified_ids=stratified_ids,
        hidden_npz=hidden_npz,
        all_core_records=[r for r in records if r.get("part_tag", "core") == "core"],
    )
    pccp_hidden_conformal = _evaluate_pccp_hidden_conformal(
        records=records,
        hidden_npz=hidden_npz,
        languages=languages,
        tau0_star=tau0_star,
        gamma_star=gamma_star,
        kappa=kappa,
        seed=42,
    )
    thinking_a9 = _evaluate_thinking_ablation_a9(
        base_records=records,
        thinking_results_path=thinking_results_path,
        prompts_path=prompts_path,
        canonical_cal=canonical_cal,
        languages=languages,
        beta_star=beta_star,
        tau0_star=tau0_star,
    )

    # Plot Figure 3 if matplotlib is installed
    figure_plotted = False
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.6, 3.8))
        ax.plot([x["global_cov"] for x in alpha_sweep], [x["global_worst_cbr"] for x in alpha_sweep], "o--", label="Global Split CRC", color="#756bb1")
        ax.plot([x["unpooled_ms_cca_cov"] for x in alpha_sweep], [x["unpooled_ms_cca_worst_cbr"] for x in alpha_sweep], "^:", label="Unpooled MS-CCA", color="#d95f02")
        ax.plot([x["shrinkage_ms_cca_cov"] for x in alpha_sweep], [x["shrinkage_ms_cca_worst_cbr"] for x in alpha_sweep], "s--", label="Uniform Shrinkage (γ=0)", color="#1b9e77")
        ax.plot([x["w1_sim_shrinkage_cov"] for x in alpha_sweep], [x["w1_sim_shrinkage_worst_cbr"] for x in alpha_sweep], "D-", label="W1 Sim-Shrinkage (Ours)", color="#2ca25f")
        ax.set_xlabel("Non-Conflict Selective Coverage (↑)")
        ax.set_ylabel("Worst-Language Contradiction Miss Rate (↓)")
        ax.set_title("Risk–Coverage Frontier Across Target Risk α ∈ [0.05, 0.25]")
        ax.legend(frameon=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        Path(fig_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_path, dpi=300)
        plt.close(fig)
        figure_plotted = True
    except ImportError:
        figure_plotted = False

    out = {
        "n_records": len(records),
        "n_entities": len({r["entity_id"] for r in records}),
        "n_eval_entities": len(eval_entities),
        "n_languages": len(languages),
        "figure_plotted": figure_plotted,
        "val_tuning": val_cfg,
        "hyperparams_used": {"beta": beta_star, "tau0": tau0_star, "gamma": gamma_star, "kappa": kappa},
        "parity_by_length": parity_summary,
        "matched_factorial_h1": matched_factorial_h1,
        "whitespace_english_h1": whitespace_english_h1,
        "wrapper_ablation_a10": wrapper_ablation_a10,
        "per_relation_h1": per_relation_h1,
        "ablation_beta": ablation_betas,
        "alpha_sweep": alpha_sweep,
        "ablation_matrix_6_plus_1": ablation_matrix,
        "sota_uq_baselines": sota_uq,
        "pccp_hidden_conformal": pccp_hidden_conformal,
        "thinking_ablation_a9": thinking_a9,
        "exchangeable_unit_eval": _run_exchangeable_unit_eval(
            eval_rec, val_rec, languages, seeds, beta_star, tau0_star, gamma_star, kappa
        ),
        "small_n_learning_curve": _run_small_n_learning_curve(
            eval_rec, val_rec, languages, seeds, beta_star, tau0_star, gamma_star, kappa
        ),
        "greedy_truncation_audit": _audit_greedy_truncation(records),
        "canonical_heldout_eval": canonical_eval,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="V2.0 Q1 Statistical Analysis & Conformal Evaluation.")
    parser.add_argument("--prompts", type=str, default="data/processed/pccp_v2_qwen3.jsonl.gz")
    parser.add_argument("--results", type=str, default="outputs/colab_qwen3_4b_v2.jsonl.gz")
    parser.add_argument("--out", type=str, default="outputs/pccp_v2_q1_summary.json")
    parser.add_argument("--fig", type=str, default="outputs/figures/fig3_risk_coverage.pdf")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--tau0", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--kappa", type=float, default=None)
    parser.add_argument("--ood-prompts", type=str, default=None)
    parser.add_argument("--ood-results", type=str, default=None)
    parser.add_argument("--hidden-npz", type=str, default=None)
    parser.add_argument("--thinking-results", type=str, default=None)
    parser.add_argument("--stratified-ids", type=str, default="data/processed/stratified_600_test_ids.json")
    args = parser.parse_args()

    res = evaluate_model_logs(
        args.prompts,
        args.results,
        args.out,
        args.fig,
        fixed_beta=args.beta,
        fixed_tau0=args.tau0,
        fixed_gamma=args.gamma,
        kappa=args.kappa,
        ood_prompts_path=args.ood_prompts,
        ood_results_path=args.ood_results,
        hidden_npz_path=args.hidden_npz,
        thinking_results_path=args.thinking_results,
        stratified_ids_path=args.stratified_ids,
    )
    can = res.get("canonical_heldout_eval", {})
    print(f"Summary saved -> {args.out}")
    print(f"worst_lang_cbr_a005: {can.get('worst_cbr_alpha_0_05', 'N/A')}")
    print(f"conflict_auroc_span: {can.get('auroc', 'N/A')}")
    print(f"non_conflict_coverage_a005: {can.get('non_conflict_cov_alpha_0_05', 'N/A')}")
