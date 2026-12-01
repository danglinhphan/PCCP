"""Unit tests for scripts/build_ood_prompts.py (Wikinews OOD schema, entity disjointness, token parity)."""
import json
from pathlib import Path

from scripts.analyze_full_q1 import load_joined_records
from scripts.build_ood_prompts import (
    WIKI_CODES,
    build_natural_ood_prompts,
    build_ood_prompts,
    generate_ood_entities,
    split_news_sentences,
)


def test_split_news_sentences_filters_markup_and_short():
    raw = "Short. This is a clean Wikinews news sentence with sufficient length for testing. == Section == See http://example.com for details."
    sents = split_news_sentences(raw, "eng_Latn")
    assert len(sents) == 1
    assert "clean Wikinews news sentence" in sents[0]


def test_ood_entities_disjoint_from_full_prompts(tmp_path):
    full_path = tmp_path / "full_prompts.jsonl"
    full_path.write_text(json.dumps({"entity_id": "OodNolvira"}) + "\n", encoding="utf-8")
    ents = generate_ood_entities(10, excluded={"OodNolvira"})
    names = {e[0] for e in ents}
    assert len(names) == 10
    assert "OodNolvira" not in names


def test_build_ood_prompts_schema_and_analyze_compatibility(tmp_path):
    sents = {
        lang: [
            (f"测试 新闻 句子 {i} 报道 进展。" if lang == "cmn_Hans"
             else f"News sentence {i} in {lang} describing events.")
            for i in range(40)
        ]
        for lang in WIKI_CODES
    }
    word_tok = lambda s: len(s.split())
    full_p = tmp_path / "full.jsonl"
    full_p.write_text(json.dumps({"entity_id": "Kravolen"}) + "\n", encoding="utf-8")

    prompts = build_ood_prompts(sents, word_tok, n_entities=4, target_len=160, full_prompts_path=full_p)
    assert len(prompts) == 4 * 6 * 2
    assert all(p["domain"] == "wikinews" and p["split"] == "test" for p in prompts)
    assert all(p["meta"]["token_diff"] <= 15 for p in prompts)

    ood_p = tmp_path / "ood_prompts.jsonl"
    ood_r = tmp_path / "ood_results.jsonl"
    ood_p.write_text("\n".join(json.dumps(p) for p in prompts) + "\n", encoding="utf-8")
    ood_r.write_text(
        "\n".join(
            json.dumps({
                "sample_id": p["sample_id"],
                "entity_id": p["entity_id"],
                "margin_top2": 1.0,
                "entropy_top50": 0.5,
                "greedy_text": p["val_a"],
            })
            for p in prompts
        )
        + "\n",
        encoding="utf-8",
    )
    joined = load_joined_records(str(ood_p), str(ood_r))
    assert len(joined) == len(prompts)
    assert all(r["domain"] == "wikinews" for r in joined)
    assert all(not r["entity_id"].startswith("Ood") for r in joined)


def test_ood2_natural_flores_prompts():
    """Verify OOD-2 builds 240 natural non-synthetic parallel FLORES+ prompts."""
    from scripts.build_full_prompts import load_flores_sentences

    flores = load_flores_sentences()
    wn = {
        lang: [
            (f"这是第{i}条新闻测试句子用于构建背景。" if lang == "cmn_Hans"
             else f"Natural news sentence {i} in {lang} describing events.")
            for i in range(40)
        ]
        for lang in WIKI_CODES
    }
    word_tok = lambda s: len(s.split())
    nat = build_natural_ood_prompts(wn, flores, word_tok, target_len=240)
    assert len(nat) == 240
    assert all(p["domain"] == "natural_flores" and p["part_tag"] == "ood_natural" for p in nat)
    assert all(p["entity_id"].startswith("nat_flores_") for p in nat)
    assert all(p["meta"]["token_diff"] <= 5 for p in nat)
