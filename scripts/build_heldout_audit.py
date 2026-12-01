"""Build a strictly disjoint N=180 (30/lang) held-out blind classifier audit set from V2/V4/V5 core outputs."""
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyze_v3_all import _classify_item

LANGS = ["eng_Latn", "swe_Latn", "deu_Latn", "rus_Cyrl", "tur_Latn", "cmn_Hans"]
MODEL_PATHS = {
    "qwen3_4b": Path("outputs/v2_colab_qwen3_4b_bf16.jsonl.gz"),
    "qwen3_8b": Path("outputs/v2_colab_qwen3_8b_bf16.jsonl.gz"),
    "qwen3_14b": Path("outputs/v5/qwen3_14b/qwen3_14b_core_greedy.jsonl.gz"),
    "deepseek_r1_llama8b": Path("outputs/v4/deepseek_r1_llama8b/deepseek_core_greedy.jsonl.gz"),
    "gemma3_4b": Path("outputs/v2_colab_gemma3_4b_bf16.jsonl.gz"),
    "llama3_2_3b": Path("outputs/v2_colab_llama3_2_3b_bf16.jsonl.gz"),
    "ministral_8b": Path("outputs/v2_colab_ministral_8b_bf16.jsonl.gz"),
}


def _load_existing_audit_keys() -> tuple[set[str], set[tuple[str, str]]]:
    existing_ids: set[str] = set()
    existing_ent_lang: set[tuple[str, str]] = set()
    for p in list(Path("outputs").rglob("*audit*.jsonl")) + list(Path("outputs").rglob("*audit*.json")):
        if "heldout_audit" in p.name or "kappa_audit" in p.name:
            continue
        text = p.read_text(encoding="utf-8").strip()
        if not text:
            continue
        items = json.loads(text) if p.suffix == ".json" else [json.loads(l) for l in text.splitlines() if l.strip()]
        if isinstance(items, list):
            for obj in items:
                for key in ("sample_id", "audit_id", "uid"):
                    if key in obj and obj[key]:
                        existing_ids.add(str(obj[key]))
                if obj.get("Lq") and obj.get("entity_id"):
                    existing_ent_lang.add((str(obj["Lq"]), str(obj["entity_id"])))
    return existing_ids, existing_ent_lang


def main(seed: int = 20261201) -> None:
    rng = random.Random(seed)
    existing_ids, existing_ent_lang = _load_existing_audit_keys()

    pool: dict[str, list[dict]] = defaultdict(list)
    for m, path in MODEL_PATHS.items():
        if not path.exists():
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("split") not in ("cal", "test"):
                    continue
                sid = f"{m}:{r['sample_id']}"
                if str(r["sample_id"]) in existing_ids or sid in existing_ids:
                    continue
                if (str(r.get("Lq", "")), str(r.get("entity_id", ""))) in existing_ent_lang:
                    continue
                if r.get("Lq") in LANGS:
                    pool[r["Lq"]].append({**r, "model": m, "uid": sid})

    blind_rows, key_rows = [], []
    for lang in LANGS:
        items = pool[lang]
        rng.shuffle(items)
        chosen = items[:30]
        for it in chosen:
            pred = _classify_item(it["greedy_text"], it)
            blind_rows.append({
                "uid": it["uid"],
                "model": it["model"],
                "relation": it.get("relation", ""),
                "Lq": it["Lq"],
                "val_a": it["val_a"],
                "val_b": it["val_b"],
                "greedy_text": it["greedy_text"],
            })
            key_rows.append({
                "uid": it["uid"],
                "c": it["c"],
                "rule_label": pred,
            })

    out_dir = Path("outputs/v5")
    out_dir.mkdir(parents=True, exist_ok=True)
    blind_path = out_dir / "heldout_audit_blind.jsonl"
    key_path = out_dir / "heldout_audit_key.jsonl"
    blind_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in blind_rows) + "\n")
    key_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in key_rows) + "\n")
    print(f"Saved {len(blind_rows)} blind items -> {blind_path} (key -> {key_path})")


if __name__ == "__main__":
    main()
