"""Score independent external human annotations against outputs/v5/heldout_audit_key.jsonl.

Supports:
  1. Exporting blind items to UTF-8-SIG CSV for spreadsheet annotation:
     python scripts/score_heldout_audit.py --export-csv outputs/v5/heldout_audit_blind.csv
  2. Scoring 1 or more (.jsonl or .csv) human annotation files:
     python scripts/score_heldout_audit.py --key outputs/v5/heldout_audit_key.jsonl \
       --annotations ann1.csv ann2.csv --out outputs/v5/heldout_audit_results.json
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

VALID_LABELS = frozenset({"CONFLICT_REPORTED", "VAL_A", "VAL_B", "OTHER"})
LABEL_ORDER = ("CONFLICT_REPORTED", "VAL_A", "VAL_B", "OTHER")
LANGS = ("eng_Latn", "swe_Latn", "deu_Latn", "rus_Cyrl", "tur_Latn", "cmn_Hans")


def cohens_kappa(y1: Sequence[str], y2: Sequence[str]) -> float:
    """Compute Cohen's kappa between two equal-length label sequences."""
    if len(y1) != len(y2) or not y1:
        raise ValueError("y1 and y2 must be non-empty sequences of equal length")
    labels = sorted(set(y1) | set(y2))
    n = len(y1)
    po = sum(a == b for a, b in zip(y1, y2)) / n
    c1, c2 = Counter(y1), Counter(y2)
    pe = sum((c1[lbl] / n) * (c2[lbl] / n) for lbl in labels)
    return 1.0 if pe >= 1.0 else (po - pe) / (1.0 - pe)


def fleiss_kappa(ratings: Sequence[Sequence[str]], categories: Sequence[str]) -> float:
    """Compute Fleiss' kappa for N items rated by k >= 2 annotators."""
    n = len(ratings)
    if n == 0:
        raise ValueError("ratings must be non-empty")
    k = len(ratings[0])
    if k < 2:
        raise ValueError("Fleiss' kappa requires at least 2 annotators")

    cat_idx = {c: i for i, c in enumerate(categories)}
    counts = np.zeros((n, len(categories)), dtype=np.float64)
    for i, row in enumerate(ratings):
        if len(row) != k:
            raise ValueError("All items must have the same number of ratings")
        for lbl in row:
            counts[i, cat_idx[lbl]] += 1.0

    p_j = counts.sum(axis=0) / (n * k)
    pe = float(np.sum(p_j ** 2))
    p_i = (np.sum(counts ** 2, axis=1) - k) / (k * (k - 1))
    p_bar = float(np.mean(p_i))
    return 1.0 if pe >= 1.0 else (p_bar - pe) / (1.0 - pe)


def _bootstrap_kappa_ci(
    y1: Sequence[str], y2: Sequence[str], seed: int = 42, n_boot: int = 2000
) -> List[float]:
    rng = np.random.default_rng(seed)
    n = len(y1)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = cohens_kappa([y1[i] for i in idx], [y2[i] for i in idx])
    return [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]


def _to_binary(labels: Sequence[str]) -> List[str]:
    return ["CONFLICT_REPORTED" if lbl == "CONFLICT_REPORTED" else "NON_CONFLICT" for lbl in labels]


def _extract_lang(uid: str, row_lang: str | None = None) -> str:
    if row_lang in LANGS:
        return row_lang
    for lang in LANGS:
        if f"_{lang}_" in uid or uid.endswith(f"_{lang}"):
            return lang
    return "unknown"


def load_key(key_path: Path) -> Tuple[List[str], Dict[str, str], Dict[str, str]]:
    """Load uid order, rule_label map, and language map from heldout_audit_key.jsonl."""
    uids: List[str] = []
    rule_map: Dict[str, str] = {}
    lang_map: Dict[str, str] = {}
    for line in key_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        uid = str(obj["uid"])
        lbl = str(obj["rule_label"]).strip()
        if lbl not in VALID_LABELS:
            raise ValueError(f"Invalid rule_label {lbl!r} for uid {uid!r} in {key_path}")
        if uid in rule_map:
            raise ValueError(f"Duplicate uid {uid!r} in key file {key_path}")
        uids.append(uid)
        rule_map[uid] = lbl
        lang_map[uid] = _extract_lang(uid, obj.get("Lq"))
    if not uids:
        raise ValueError(f"Key file {key_path} is empty")
    return uids, rule_map, lang_map


def load_annotations(ann_path: Path, expected_uids: Sequence[str]) -> Dict[str, str]:
    """Load and validate a single annotator's .jsonl or .csv file."""
    labels: Dict[str, str] = {}
    suffix = ann_path.suffix.lower()
    if suffix == ".csv":
        with ann_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "uid" not in reader.fieldnames:
                raise ValueError(f"CSV {ann_path} must contain a 'uid' column")
            label_col = "human_label" if "human_label" in reader.fieldnames else (
                "label" if "label" in reader.fieldnames else None
            )
            if label_col is None:
                raise ValueError(f"CSV {ann_path} must contain 'human_label' or 'label' column")
            rows = list(reader)
    elif suffix in (".jsonl", ".json"):
        text = ann_path.read_text(encoding="utf-8").strip()
        if suffix == ".json" and text.startswith("["):
            rows = json.loads(text)
            label_col = "human_label"
        else:
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
            label_col = "human_label"
    else:
        raise ValueError(f"Unsupported annotation format {ann_path.suffix!r} for {ann_path}")

    for row in rows:
        uid = str(row.get("uid", "")).strip()
        raw_lbl = row.get(label_col) if label_col in row else row.get("label")
        lbl = str(raw_lbl or "").strip()
        if not uid:
            raise ValueError(f"Empty uid encountered in {ann_path}")
        if uid in labels:
            raise ValueError(f"Duplicate uid {uid!r} in {ann_path}")
        if lbl not in VALID_LABELS:
            raise ValueError(f"Invalid label {lbl!r} for uid {uid!r} in {ann_path} (valid: {sorted(VALID_LABELS)})")
        labels[uid] = lbl

    expected_set = set(expected_uids)
    got_set = set(labels.keys())
    missing = sorted(expected_set - got_set)
    extra = sorted(got_set - expected_set)
    if missing or extra:
        raise ValueError(
            f"UID mismatch in {ann_path}: {len(missing)} missing (e.g. {missing[:3]}), "
            f"{len(extra)} extra (e.g. {extra[:3]})"
        )
    return labels


def export_blind_csv(blind_path: Path, csv_out: Path) -> int:
    """Export heldout_audit_blind.jsonl to UTF-8-SIG CSV with blank human_label column."""
    rows = [json.loads(line) for line in blind_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["uid", "model", "relation", "Lq", "val_a", "val_b", "greedy_text", "human_label"]
    with csv_out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "uid": r["uid"],
                "model": r["model"],
                "relation": r["relation"],
                "Lq": r["Lq"],
                "val_a": r["val_a"],
                "val_b": r["val_b"],
                "greedy_text": r["greedy_text"],
                "human_label": "",
            })
    return len(rows)


def _pair_metrics(y_rule: Sequence[str], y_human: Sequence[str], with_ci: bool = True) -> dict:
    agree4 = sum(a == b for a, b in zip(y_rule, y_human)) / len(y_rule)
    k4 = cohens_kappa(y_rule, y_human)
    yr_b, yh_b = _to_binary(y_rule), _to_binary(y_human)
    agree_bin = sum(a == b for a, b in zip(yr_b, yh_b)) / len(yr_b)
    k_bin = cohens_kappa(yr_b, yh_b)
    res = {
        "n": len(y_rule),
        "agreement_4class": round(agree4, 4),
        "kappa_4class": round(k4, 4),
        "agreement_binary_conflict": round(agree_bin, 4),
        "kappa_binary_conflict": round(k_bin, 4),
    }
    if with_ci:
        res["kappa_4class_ci95"] = _bootstrap_kappa_ci(y_rule, y_human)
        res["kappa_binary_conflict_ci95"] = _bootstrap_kappa_ci(yr_b, yh_b)
    return res


def score_annotations(
    key_path: Path, annotation_paths: Sequence[Path], out_path: Path | None = None
) -> dict:
    """Compute per-annotator, pairwise, Fleiss, and consensus-vs-rule metrics."""
    if not annotation_paths:
        raise ValueError("At least one annotation file is required")

    uids, rule_map, lang_map = load_key(key_path)
    y_rule = [rule_map[u] for u in uids]

    ann_names: List[str] = []
    ann_maps: List[Dict[str, str]] = []
    for p in annotation_paths:
        ann_names.append(p.stem)
        ann_maps.append(load_annotations(p, uids))

    per_annotator = {}
    for name, amap in zip(ann_names, ann_maps):
        y_h = [amap[u] for u in uids]
        overall = _pair_metrics(y_rule, y_h, with_ci=True)
        per_lang = {}
        for lang in LANGS:
            idx = [i for i, u in enumerate(uids) if lang_map[u] == lang]
            if idx:
                per_lang[lang] = _pair_metrics([y_rule[i] for i in idx], [y_h[i] for i in idx], with_ci=False)
        per_annotator[name] = {"overall": overall, "per_language": per_lang}

    report: dict = {
        "n_total": len(uids),
        "n_annotators": len(ann_names),
        "annotators": ann_names,
        "per_annotator_vs_rule": per_annotator,
    }

    if len(ann_names) >= 2:
        pairwise = {}
        for i, j in combinations(range(len(ann_names)), 2):
            yi = [ann_maps[i][u] for u in uids]
            yj = [ann_maps[j][u] for u in uids]
            pairwise[f"{ann_names[i]}__vs__{ann_names[j]}"] = _pair_metrics(yi, yj, with_ci=True)

        ratings4 = [[amap[u] for amap in ann_maps] for u in uids]
        ratings_bin = [[_to_binary([amap[u]])[0] for amap in ann_maps] for u in uids]
        fleiss_per_lang = {}
        for lang in LANGS:
            idx = [i for i, u in enumerate(uids) if lang_map[u] == lang]
            if idx:
                fleiss_per_lang[lang] = {
                    "n": len(idx),
                    "fleiss_kappa_4class": round(fleiss_kappa([ratings4[i] for i in idx], LABEL_ORDER), 4),
                    "fleiss_kappa_binary_conflict": round(
                        fleiss_kappa([ratings_bin[i] for i in idx], ("CONFLICT_REPORTED", "NON_CONFLICT")), 4
                    ),
                }

        # Strict majority consensus (> k / 2)
        k = len(ann_names)
        cons_rule, cons_human, tie_uids = [], [], []
        for u in uids:
            votes = Counter(amap[u] for amap in ann_maps)
            top_lbl, top_cnt = votes.most_common(1)[0]
            if top_cnt > k / 2:
                cons_rule.append(rule_map[u])
                cons_human.append(top_lbl)
            else:
                tie_uids.append(u)

        consensus_vs_rule = (
            _pair_metrics(cons_rule, cons_human, with_ci=True)
            if cons_human
            else {"n": 0, "agreement_4class": None, "kappa_4class": None, "agreement_binary_conflict": None, "kappa_binary_conflict": None}
        )
        report["inter_annotator"] = {
            "pairwise": pairwise,
            "fleiss_kappa_4class": round(fleiss_kappa(ratings4, LABEL_ORDER), 4),
            "fleiss_kappa_binary_conflict": round(
                fleiss_kappa(ratings_bin, ("CONFLICT_REPORTED", "NON_CONFLICT")), 4
            ),
            "fleiss_per_language": fleiss_per_lang,
            "consensus_vs_rule": consensus_vs_rule,
            "n_unresolved_ties": len(tie_uids),
            "unresolved_tie_uids": tie_uids,
        }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export or score held-out N=180 external human audit annotations.")
    parser.add_argument("--export-csv", type=Path, default=None, help="Export blind JSONL to UTF-8-SIG CSV.")
    parser.add_argument("--blind", type=Path, default=Path("outputs/v5/heldout_audit_blind.jsonl"))
    parser.add_argument("--key", type=Path, default=Path("outputs/v5/heldout_audit_key.jsonl"))
    parser.add_argument("--annotations", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path, default=Path("outputs/v5/heldout_audit_results.json"))
    args = parser.parse_args()

    if args.export_csv is not None:
        n = export_blind_csv(args.blind, args.export_csv)
        print(f"Exported {n} blind items -> {args.export_csv}")
        return

    if not args.annotations:
        parser.error("Provide --annotations <file1> [<file2> ...] or --export-csv <out.csv>.")

    report = score_annotations(args.key, args.annotations, args.out)
    print(f"Scored {report['n_annotators']} annotator(s) on N={report['n_total']} -> {args.out}")


if __name__ == "__main__":
    main()
