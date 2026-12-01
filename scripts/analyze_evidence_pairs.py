"""CPU analysis of cross-lingual evidence-pair (lang_a, lang_b) asymmetry on V2/V4/V5 core c=1 items."""
import gzip
import json
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyze_v3_all import _classify_item

MODEL_PATHS = {
    "qwen3_4b": Path("outputs/v2_colab_qwen3_4b_bf16.jsonl.gz"),
    "qwen3_8b": Path("outputs/v2_colab_qwen3_8b_bf16.jsonl.gz"),
    "qwen3_14b": Path("outputs/v5/qwen3_14b/qwen3_14b_core_greedy.jsonl.gz"),
    "deepseek_r1_llama8b": Path("outputs/v4/deepseek_r1_llama8b/deepseek_core_greedy.jsonl.gz"),
    "gemma3_4b": Path("outputs/v2_colab_gemma3_4b_bf16.jsonl.gz"),
    "llama3_2_3b": Path("outputs/v2_colab_llama3_2_3b_bf16.jsonl.gz"),
    "ministral_8b": Path("outputs/v2_colab_ministral_8b_bf16.jsonl.gz"),
}


def main() -> None:
    out = {}
    for m, path in MODEL_PATHS.items():
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        c1 = [
            r for r in rows
            if r.get("c") == 1
            and r.get("split") in ("cal", "test")
            and r.get("part_tag", "core") in ("core", "", None)
        ]

        eng_pair_rep, non_eng_pair_rep = [], []
        prompt_match_val, other_val, conflict_rep = 0, 0, 0
        total_c1 = len(c1)

        by_pair = defaultdict(lambda: [0, 0])
        for r in c1:
            cls = _classify_item(r["greedy_text"], r)
            is_rep = 1 if cls == "CONFLICT_REPORTED" else 0
            conflict_rep += is_rep
            if cls == "VAL_A":
                if r["lang_a"] == r["Lq"]:
                    prompt_match_val += 1
                else:
                    other_val += 1
            elif cls == "VAL_B":
                if r["lang_b"] == r["Lq"]:
                    prompt_match_val += 1
                else:
                    other_val += 1

            pair = tuple(sorted([r["lang_a"], r["lang_b"]]))
            by_pair[f"{pair[0]}|{pair[1]}"][0] += is_rep
            by_pair[f"{pair[0]}|{pair[1]}"][1] += 1

            if "eng_Latn" in pair:
                eng_pair_rep.append(is_rep)
            else:
                non_eng_pair_rep.append(is_rep)

        single_val = prompt_match_val + other_val
        out[m] = {
            "n_c1": total_c1,
            "conflict_rate": conflict_rep / total_c1,
            "eng_pair_conflict_rate": sum(eng_pair_rep) / max(1, len(eng_pair_rep)),
            "non_eng_pair_conflict_rate": sum(non_eng_pair_rep) / max(1, len(non_eng_pair_rep)),
            "prompt_lang_match_share_of_single_val": prompt_match_val / max(1, single_val),
            "n_single_val": single_val,
        }
        print(
            f"{m}: c1={total_c1}, rep={out[m]['conflict_rate']:.3%}, "
            f"eng_pair={out[m]['eng_pair_conflict_rate']:.3%}, "
            f"non_eng_pair={out[m]['non_eng_pair_conflict_rate']:.3%}, "
            f"prompt_match_share={out[m]['prompt_lang_match_share_of_single_val']:.3%} (n={single_val})"
        )

    out_path = Path("outputs/v5/evidence_pair_asymmetry.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
