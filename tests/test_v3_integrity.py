"""Strict 0% overlap integrity gate across all V3 splits (ID + Controls + OOD-1 + Clean OOD-2)."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

LANGUAGES = ["eng_Latn", "swe_Latn", "deu_Latn", "rus_Cyrl", "tur_Latn", "cmn_Hans"]


def _read_gz(path: Path) -> List[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class _BandSentenceIndex:
    """Prefix-hash index for O(|ctx|) exact multi-band substring overlap detection."""

    def __init__(self, bands: Dict[str, Set[str]], prefix_len: int = 16) -> None:
        self.prefix_len = prefix_len
        self.prefix_map: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
        self.short_entries: List[Tuple[str, str]] = []
        for band, sents in bands.items():
            for s in sents:
                if len(s) >= prefix_len:
                    self.prefix_map[s[:prefix_len]].append((band, s))
                elif s:
                    self.short_entries.append((band, s))
        self.prefix_keys = set(self.prefix_map.keys())

    def find_first_overlap(self, ctx: str, exclude_band: Optional[str] = None) -> Optional[Tuple[str, str]]:
        """Return (band, sentence) for the first sentence from another band occurring in ctx."""
        for band, s in self.short_entries:
            if band != exclude_band and s in ctx:
                return (band, s)
        k = self.prefix_len
        limit = len(ctx) - k + 1
        if limit <= 0:
            return None
        pkey = self.prefix_keys
        pmap = self.prefix_map
        for i in range(limit):
            sub = ctx[i : i + k]
            if sub in pkey:
                for band, s in pmap[sub]:
                    if band != exclude_band and ctx.startswith(s, i):
                        return (band, s)
        return None


def test_overlap_detector_matches_naive_scan() -> None:
    bands = {
        "devtest": {
            "This is a sufficiently long English devtest sentence for overlap.",
            "Detta är en svensk mening som är tillräckligt lång för testning.",
            "这是一个足够长的中文测试句子用于验证前缀哈希索引。",
        },
        "ood2_clean": {
            "Another long sentence belonging specifically to ood2_clean band.",
        },
        "control_B": {
            "Control B background sentence with enough characters to index.",
        },
    }
    idx = _BandSentenceIndex(bands)

    cases = [
        ("ood1", "No overlap here at all in this clean background."),
        ("ood2_clean", "Allowed same-band: Another long sentence belonging specifically to ood2_clean band."),
        ("ood1", "Prefix text... This is a sufficiently long English devtest sentence for overlap. Suffix."),
        ("ood2_clean", "Control B background sentence with enough characters to index."),
        ("control_B", "中文前缀：这是一个足够长的中文测试句子用于验证前缀哈希索引。结束"),
    ]
    for active_band, ctx in cases:
        naive = [
            (b, s)
            for b, sents in bands.items()
            if b != active_band
            for s in sents
            if s in ctx
        ]
        fast = idx.find_first_overlap(ctx, exclude_band=active_band)
        if naive:
            assert fast is not None and fast in naive
        else:
            assert fast is None


def test_v3_zero_entity_and_background_overlap() -> None:
    v3_dir = Path("data/processed/v3")
    assert v3_dir.exists(), "Run scripts/build_v3_datasets.py first."

    flores_dev = {
        l: [json.loads(x)["text"].strip() for x in open(f"data/raw/flores_plus/{l}_dev.jsonl", encoding="utf-8")]
        for l in LANGUAGES
    }
    flores_devtest = {
        l: [json.loads(x)["text"].strip() for x in open(f"data/raw/flores_plus/{l}_devtest.jsonl", encoding="utf-8")]
        for l in LANGUAGES
    }
    bands: Dict[str, Set[str]] = {
        "devtest": {s for l in LANGUAGES for s in flores_devtest[l] if len(s) > 25},
        "ood2_clean": {flores_dev[l][i] for l in LANGUAGES for i in range(0, 350) if len(flores_dev[l][i]) > 25},
        "control_A_eval": {flores_dev[l][i] for l in LANGUAGES for i in range(350, 620) if len(flores_dev[l][i]) > 25},
        "control_A_train": {flores_dev[l][i] for l in LANGUAGES for i in range(620, 750) if len(flores_dev[l][i]) > 25},
        "control_B": {flores_dev[l][i] for l in LANGUAGES for i in range(750, 997) if len(flores_dev[l][i]) > 25},
    }
    overlap_index = _BandSentenceIndex(bands)

    for tok_key in ("qwen3", "gemma3", "llama3", "ministral"):
        id_path = Path(f"data/processed/pccp_v2_{tok_key}.jsonl.gz")
        ood1 = _read_gz(v3_dir / f"v3_ood1_{tok_key}.jsonl.gz")
        ood2 = _read_gz(v3_dir / f"v3_ood2_clean_{tok_key}.jsonl.gz")
        ctrl_ae = _read_gz(v3_dir / f"v3_control_a_eval_{tok_key}.jsonl.gz")
        ctrl_at = _read_gz(v3_dir / f"v3_control_a_train_{tok_key}.jsonl.gz")
        ctrl_b = _read_gz(v3_dir / f"v3_control_b_{tok_key}.jsonl.gz")

        assert len(ood1) == 360
        assert len(ood2) == 240
        assert len(ctrl_ae) == 300
        assert len(ctrl_at) == 120
        assert len(ctrl_b) == 300

        # 1. Entity disjointness across all splits
        split_ent_sets = {
            "ood1": {r["entity_id"] for r in ood1},
            "ood2_clean": {r["entity_id"] for r in ood2},
            "control_A_eval": {r["entity_id"] for r in ctrl_ae},
            "control_A_train": {r["entity_id"] for r in ctrl_at},
            "control_B": {r["entity_id"] for r in ctrl_b},
        }
        if id_path.exists():
            id_rows = _read_gz(id_path)
            id_val_ents = {r["entity_id"] for r in id_rows if r["split"] == "val" and r.get("part_tag") == "core"}
            id_cal_ents = {r["entity_id"] for r in id_rows if r["split"] == "cal" and r.get("part_tag") == "core"}
            id_test_ents = {r["entity_id"] for r in id_rows if r["split"] == "test" and r.get("part_tag") == "core"}
            id_fac_ents = {r["entity_id"] for r in id_rows if r.get("part_tag") == "fac"}
            id_subtest_ents = {r["entity_id"] for r in id_rows if r.get("part_tag") in ("long_ctx", "wrapper_ablation")}
            assert id_subtest_ents <= id_test_ents, "long_ctx/wrapper_ablation must stay strictly inside test entities"
            split_ent_sets.update({
                "val": id_val_ents,
                "cal": id_cal_ents,
                "test": id_test_ents,
                "fac": id_fac_ents,
            })
        names = list(split_ent_sets.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                ov = split_ent_sets[names[i]] & split_ent_sets[names[j]]
                assert not ov, f"Entity overlap between {names[i]} and {names[j]} ({tok_key}): {ov}"

        # 2. Zero FLORES devtest / cross-band overlap in any V3 split
        for name, rows in (
            ("ood1", ood1),
            ("ood2_clean", ood2),
            ("control_A_eval", ctrl_ae),
            ("control_A_train", ctrl_at),
            ("control_B", ctrl_b),
        ):
            for r in rows:
                ctx = r["context"]
                hit = overlap_index.find_first_overlap(ctx, exclude_band=name)
                assert hit is None, f"{name} ({tok_key}) leaked {hit[0]} sentence: {hit[1]!r}"
                # Clean OOD-2 & controls must not contain literal 'conflict' / '冲突'
                if name != "ood1":
                    assert "conflict" not in ctx.lower() and "冲突" not in ctx, f"Lexical leak in {name}: {r['sample_id']}"
                # Verify <= 5 token parity
                assert r["meta"]["token_diff"] <= 5, f"Token parity > 5 in {name} ({tok_key}): {r['meta']}"
