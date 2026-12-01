"""Gift-First Deliverable: Full 1,012-sentence FLORES-200 Token Fertility Audit across 6 languages & 5 tokenizers."""
import json
from pathlib import Path
from transformers import AutoTokenizer

MODELS = {
    "qwen3": "Qwen/Qwen3-4B",
    "gemma3": "unsloth/gemma-3-4b-it",
    "llama3.1": "unsloth/Meta-Llama-3.1-8B-Instruct",
    "ministral": "mistralai/Ministral-8B-Instruct-2410",
    "glm4": "THUDM/glm-4-9b-chat",
}

LANG_FILES = {
    "eng": "data/raw/flores_plus/eng_Latn_devtest.jsonl",
    "swe": "data/raw/flores_plus/swe_Latn_devtest.jsonl",
    "deu": "data/raw/flores_plus/deu_Latn_devtest.jsonl",
    "rus": "data/raw/flores_plus/rus_Cyrl_devtest.jsonl",
    "tur": "data/raw/flores_plus/tur_Latn_devtest.jsonl",
    "cmn": "data/raw/flores_plus/cmn_Hans_devtest.jsonl",
}


def run_audit(output_path: str = "outputs/token_fertility_audit.json") -> None:
    texts = {
        lang: [json.loads(line)["text"] for line in Path(path).open("r", encoding="utf-8") if line.strip()]
        for lang, path in LANG_FILES.items()
    }
    n_sents = len(texts["eng"])
    results = {"n_sentences": n_sents, "models": {}}

    for m_key, m_id in MODELS.items():
        try:
            tok = AutoTokenizer.from_pretrained(m_id, trust_remote_code=True)
            counts = {
                lang: sum(len(x) for x in tok(sents, add_special_tokens=False)["input_ids"])
                for lang, sents in texts.items()
            }
            eng_c = max(1, counts["eng"])
            ratios = {lang: round(c / eng_c, 3) for lang, c in counts.items()}
            results["models"][m_key] = {"total_tokens": counts, "fertility_ratio_vs_eng": ratios}
            print(f"[OK] {m_key}: {ratios}")
        except Exception as exc:
            results["models"][m_key] = {"error": str(exc)}
            print(f"[ERR] {m_key}: {exc}")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved full {n_sents}-sentence fertility audit to {output_path}")


if __name__ == "__main__":
    run_audit()
