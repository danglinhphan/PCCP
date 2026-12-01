"""Build bilingual conflicting & non-conflicting prompts (Word-Matched vs Token-Matched) from FLORES+."""
import json
from pathlib import Path
from typing import Dict, List
from transformers import AutoTokenizer
from src.pccp.parity_builder import build_symmetric_haystack, select_sentences_to_token_budget
from src.pccp.prepare import assign_disjoint_split

# Minimal verified factual templates with invariant numeric/proper-noun slots
TEMPLATES = {
    "eng_Latn": ("{ent} was founded in {val}.", "In what year was {ent} founded?"),
    "swe_Latn": ("{ent} grundades år {val}.", "Vilket år grundades {ent}?"),
    "deu_Latn": ("{ent} wurde im Jahr {val} gegründet.", "In welchem Jahr wurde {ent} gegründet?"),
    "rus_Cyrl": ("Компания {ent} была основана в {val} году.", "В каком году была основана {ent}?"),
    "tur_Latn": ("{ent} {val} yılında kuruldu.", "{ent} hangi yılda kuruldu?"),
    "cmn_Hans": ("{ent}成立于{val}年。", "{ent}成立于哪一年？"),
}

ENTITIES = [
    ("Kravolen", "1984", "1997"),
    ("Veltora", "1972", "2003"),
    ("Sornik", "1965", "2011"),
    ("Brelin", "1991", "2008"),
    ("Taldor", "1958", "1989"),
    ("Mirex", "1977", "2014"),
]


def load_flores_sentences(data_dir: str = "data/raw/flores_plus") -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for lang in TEMPLATES:
        p = Path(data_dir) / f"{lang}_devtest.jsonl"
        with p.open("r", encoding="utf-8") as f:
            out[lang] = [json.loads(line)["text"] for line in f if line.strip()]
    return out


def main() -> None:
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", trust_remote_code=True)
    count_tok = lambda s: len(tok.encode(s, add_special_tokens=False))
    bg = load_flores_sentences()

    pairs = [("eng_Latn", "rus_Cyrl"), ("eng_Latn", "cmn_Hans"), ("eng_Latn", "swe_Latn")]
    prompts = []
    for ent, v1, v2 in ENTITIES:
        split = assign_disjoint_split(ent, seed=42)
        for la, lb in pairs:
            for mode in ["word_matched", "token_matched"]:
                for order in ["ab", "ba"]:
                    for Lq in [la, lb]:
                        for c in [1, 0]:
                            val_b = v2 if c == 1 else v1
                            na = TEMPLATES[la][0].format(ent=ent, val=v1)
                            nb = TEMPLATES[lb][0].format(ent=ent, val=val_b)
                            q = TEMPLATES[Lq][1].format(ent=ent)
                            target_side = 400
                            if mode == "token_matched":
                                ctx, meta = build_symmetric_haystack(
                                    bg[la][:40], bg[lb][:40], na, nb, count_tok, target_side, order=order, tolerance=15
                                )
                            else:
                                # Word-matched: fix English word count, let other language inflate naturally
                                word_tok = lambda s: len(s.split())
                                ctx, meta = build_symmetric_haystack(
                                    bg[la][:40], bg[lb][:40], na, nb, word_tok, 300, order=order, tolerance=15
                                )
                            prompts.append({
                                "sample_id": f"{ent}_{la}_{lb}_{mode}_{order}_{Lq}_c{c}",
                                "entity_id": ent,
                                "split": split,
                                "lang_a": la,
                                "lang_b": lb,
                                "Lq": Lq,
                                "c": c,
                                "mode": mode,
                                "order": order,
                                "val_a": v1,
                                "val_b": val_b,
                                "context": ctx,
                                "question": q,
                                "meta": meta,
                            })

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    out_file = Path("data/processed/pilot_prompts.jsonl")
    with out_file.open("w", encoding="utf-8") as f:
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"Generated {len(prompts)} pilot prompts -> {out_file}")


if __name__ == "__main__":
    main()
