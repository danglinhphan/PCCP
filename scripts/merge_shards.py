"""Merge sharded .jsonl and _hidden.npz files into unified outputs."""
import argparse, json, re
from collections import Counter
from pathlib import Path
import numpy as np


def extract_relation_answer(text: str, val_a: str, val_b: str) -> str:
    norm = re.sub(r"['’](?:da|de|ta|te|ya|ye|nın|nin|nun|nün|ndan|nden)\b", "", text.lower())
    for val in (val_a, val_b):
        v_low = val.lower()
        if v_low in norm:
            return val
        if len(v_low) >= 4 and v_low[:4] in norm and not v_low.isdigit():
            return val
    return "NONE"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shard-dir", default="outputs/shards")
    p.add_argument("--prefix", required=True, help="e.g. full_qwen3_4b")
    p.add_argument("--out-prefix", required=True, help="e.g. outputs/full_qwen3_4b")
    args = p.parse_args()

    sdir = Path(args.shard_dir)
    jfiles = sorted(sdir.glob(f"{args.prefix}_part*.jsonl"))
    nfiles = sorted(sdir.glob(f"{args.prefix}_part*_hidden.npz"))
    assert jfiles, f"No shards found for {args.prefix} in {sdir}"

    recs, hidden = [], {}
    for jf in jfiles:
        for line in jf.open("r", encoding="utf-8"):
            if line.strip():
                recs.append(json.loads(line))
    for nf in nfiles:
        npz = np.load(nf)
        for k in npz.files:
            hidden[k] = npz[k]

    out_j = Path(f"{args.out_prefix}.jsonl")
    out_n = Path(f"{args.out_prefix}_hidden.npz")
    with out_j.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if hidden:
        np.savez_compressed(out_n, **hidden)

    trunc = sum(1 for r in recs if len(r.get("step_trace", [])) >= 128)
    rel_tot, rel_ok = Counter(), Counter()
    for r in recs:
        rel = r.get("relation", "unknown")
        rel_tot[rel] += 1
        if extract_relation_answer(r.get("greedy_text", ""), str(r.get("val_a", "")), str(r.get("val_b", ""))) != "NONE":
            rel_ok[rel] += 1
    print(f"Merged {len(recs)} records -> {out_j}, {len(hidden)} hidden states -> {out_n}")
    print(f"Truncation (>=128): {trunc}/{len(recs)} ({trunc/len(recs)*100:.2f}%)")
    for rel in sorted(rel_tot):
        print(f"  {rel}: {rel_ok[rel]}/{rel_tot[rel]} ({rel_ok[rel]/rel_tot[rel]*100:.1f}%)")


if __name__ == "__main__":
    main()
