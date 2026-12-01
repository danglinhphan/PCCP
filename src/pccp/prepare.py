"""Frozen data preparation and entity-disjoint splitting for PCCP (OUT_OF_SCOPE after Phase 3)."""
import hashlib
from dataclasses import dataclass
from typing import List, Dict, Tuple


@dataclass(frozen=True)
class ConflictSample:
    sample_id: str
    entity_id: str
    lang_a: str
    lang_b: str
    query_lang: str
    val_a: str
    val_b: str
    is_conflict: int
    mode: str  # "word_matched" or "token_matched"
    target_length: int
    order: str  # "ab" or "ba"


def assign_disjoint_split(entity_id: str, seed: int = 42) -> str:
    """Deterministically assign entity_id to val (20%), cal (30%), or test (50%) without leakage."""
    digest = hashlib.sha256(f"{seed}:{entity_id}".encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    if bucket < 20:
        return "val"
    if bucket < 50:
        return "cal"
    return "test"


def verify_disjoint_splits(records: List[ConflictSample], seed: int = 42) -> Tuple[bool, Dict[str, int]]:
    """Verify zero entity overlap across val, cal, and test splits."""
    split_entities: Dict[str, set] = {"val": set(), "cal": set(), "test": set()}
    for r in records:
        sp = assign_disjoint_split(r.entity_id, seed=seed)
        split_entities[sp].add(r.entity_id)

    overlap_vc = split_entities["val"] & split_entities["cal"]
    overlap_vt = split_entities["val"] & split_entities["test"]
    overlap_ct = split_entities["cal"] & split_entities["test"]
    ok = len(overlap_vc) == 0 and len(overlap_vt) == 0 and len(overlap_ct) == 0
    counts = {k: len(v) for k, v in split_entities.items()}
    return ok, counts
