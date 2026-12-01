"""Unit tests for parity_builder, disjoint splits, and CPU float64 metrics."""
from src.pccp.prepare import ConflictSample, verify_disjoint_splits
from src.pccp.parity_builder import build_symmetric_haystack
from evals.metrics import shannon_entropy_fp64, mondrian_conformal_threshold, compute_pef
import numpy as np


def _word_tok(s: str) -> int:
    return len(s.split())


def test_disjoint_splits():
    samples = [
        ConflictSample(f"id_{i}", f"ent_{i % 20}", "eng", "swe", "eng", "1991", "1992", 1, "token_matched", 1000, "ab")
        for i in range(60)
    ]
    ok, counts = verify_disjoint_splits(samples, seed=42)
    assert ok
    assert sum(counts.values()) == 20


def test_symmetric_haystack_tolerance():
    sents_a = [f"Sentence alpha number {i} with some extra words." for i in range(40)]
    sents_b = [f"Mening beta nummer {i} med några extra ord." for i in range(40)]
    ctx, meta = build_symmetric_haystack(
        sents_a, sents_b, "Entity X founded 1991.", "Entitet X grundad 1992.",
        count_tokens=_word_tok, target_tokens_per_side=80, tolerance=15
    )
    assert meta["token_diff"] <= 15
    assert abs(meta["pos_a_ratio"] - 0.5) <= 0.15


def test_entropy_and_conformal():
    ent = shannon_entropy_fp64(np.array([10.0, 10.0, 0.0]))
    assert ent > 0.6
    thr = mondrian_conformal_threshold(np.array([0.1, 0.5, 0.9, 1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]), alpha=0.10)
    assert isinstance(thr, float)
    assert compute_pef(0.02, 0.01) is None
    assert abs(compute_pef(0.40, 0.20) - 0.50) < 1e-9


def test_cjk_jieba_trimming_within_5_tokens():
    """Verify build_symmetric_haystack achieves <= 5 token diff on non-whitespace CJK Chinese."""
    sents_a = [f"English sentence number {i} describing global economic developments and statistics." for i in range(40)]
    sents_b = [f"这是第{i}条没有空格分隔的中文测试新闻句子，用于验证分词截断精度。" for i in range(40)]
    char_tok = lambda s: len(s)
    ctx, meta = build_symmetric_haystack(
        sents_a,
        sents_b,
        "Kravolen was founded in 1984.",
        "Kravolen成立于1984年。",
        count_tokens=char_tok,
        target_tokens_per_side=250,
        tolerance=5,
    )
    assert meta["token_diff"] <= 5
    assert "Kravolen成立于1984年。" in ctx


def test_v2_disjoint_ranges_and_zero_cross_lang_coupling():
    """Verify V2 dataset has 0% range overlap, 0% entity overlap, and 1-entity-1-lang in cal/test."""
    from scripts.build_full_prompts import SPLIT_RANGES, build_v2_dataset

    # Check FLORES+ ranges are strictly disjoint and ordered
    ranges = sorted(SPLIT_RANGES.values())
    for i in range(len(ranges) - 1):
        assert ranges[i][1] <= ranges[i + 1][0]

    prompts, _, _ = build_v2_dataset("Qwen/Qwen3-4B", dry_run=True, local_files_only=True)
    core = [p for p in prompts if p["part_tag"] == "core"]
    fac = [p for p in prompts if p["part_tag"] == "fac"]

    ents_by_split = {}
    for r in core + fac:
        ents_by_split.setdefault(r["split"], set()).add(r["entity_id"])
    assert len(ents_by_split["val"] & ents_by_split["cal"]) == 0
    assert len(ents_by_split["val"] & ents_by_split["test"]) == 0
    assert len(ents_by_split["cal"] & ents_by_split["test"]) == 0
    assert len(ents_by_split["fac"] & (ents_by_split["val"] | ents_by_split["cal"] | ents_by_split["test"])) == 0

    for sp in ("val", "cal", "test"):
        ent_langs = {}
        for r in core:
            if r["split"] == sp:
                ent_langs.setdefault(r["entity_id"], set()).add(r["Lq"])
        assert all(len(ls) == 1 for ls in ent_langs.values()), f"Cross-lang coupling found in {sp}"

    assert all(
        r["meta"]["token_diff"] <= 5
        for r in prompts
        if r["mode"] == "token_matched"
    )
