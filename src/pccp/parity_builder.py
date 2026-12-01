"""2x2 Causal Parity-Controlled Haystack Builder (Word-Matched vs Token-Matched)."""
import re
from typing import Callable, List, Tuple
import jieba

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _trim_last_unit(text: str) -> str:
    """Trim one word (whitespace) or jieba/char unit (non-whitespace / CJK) from text end."""
    words = text.split()
    if len(words) > 1 and not _CJK_RE.search(text):
        return " ".join(words[:-1])
    parts = [p for p in jieba.lcut(text) if p]
    if len(parts) > 1:
        return "".join(parts[:-1]).strip()
    if len(text) > 1:
        return text[:-1].strip()
    return ""


def _trim_first_unit(text: str) -> str:
    """Trim one word or jieba/char unit from text start when post-context is exhausted."""
    words = text.split()
    if len(words) > 1 and not _CJK_RE.search(text):
        return " ".join(words[1:])
    parts = [p for p in jieba.lcut(text) if p]
    if len(parts) > 1:
        return "".join(parts[1:]).strip()
    if len(text) > 1:
        return text[1:].strip()
    return ""


def select_sentences_to_token_budget(
    sentences: List[str],
    count_tokens: Callable[[str], int],
    target_tokens: int,
    tolerance: int = 5,
) -> Tuple[str, int]:
    """Greedily pack complete sentences to match target_tokens within +/- tolerance."""
    chosen: List[str] = []
    running = 0
    for sent in sentences:
        t = count_tokens(sent)
        if running + t <= target_tokens + tolerance:
            chosen.append(sent)
            running += t
        if abs(running - target_tokens) <= tolerance:
            break
    text = " ".join(chosen)
    return text, count_tokens(text)


def build_symmetric_haystack(
    bg_a_sentences: List[str],
    bg_b_sentences: List[str],
    needle_a: str,
    needle_b: str,
    count_tokens: Callable[[str], int],
    target_tokens_per_side: int,
    order: str = "ab",
    tolerance: int = 5,
) -> Tuple[str, dict]:
    """Build a position-balanced bilingual haystack with <= tolerance token asymmetry."""
    half = target_tokens_per_side // 2
    a_pre, t_a_pre = select_sentences_to_token_budget(bg_a_sentences, count_tokens, half, tolerance=5)
    a_post, t_a_post = select_sentences_to_token_budget(
        bg_a_sentences[::-1], count_tokens, max(0, target_tokens_per_side - t_a_pre), tolerance=5
    )
    actual_a = count_tokens(f"{a_pre} {needle_a} {a_post}".strip())

    b_pre, t_b_pre = select_sentences_to_token_budget(bg_b_sentences, count_tokens, half, tolerance=5)
    rem_b = max(0, actual_a - t_b_pre - count_tokens(needle_b))
    b_post, t_b_post = select_sentences_to_token_budget(
        bg_b_sentences[::-1], count_tokens, rem_b, tolerance=min(5, tolerance)
    )

    block_a = f"{a_pre} {needle_a} {a_post}".strip()
    block_b = f"{b_pre} {needle_b} {b_post}".strip()
    tok_a = count_tokens(block_a)
    tok_b = count_tokens(block_b)

    max_tol = min(tolerance, 5)
    while abs(tok_a - tok_b) > max_tol:
        if tok_a > tok_b:
            if a_post:
                next_post = _trim_last_unit(a_post)
                if next_post == a_post:
                    next_post = ""
                a_post = next_post
            elif a_pre:
                next_pre = _trim_first_unit(a_pre)
                if next_pre == a_pre:
                    next_pre = ""
                a_pre = next_pre
            else:
                break
            block_a = f"{a_pre} {needle_a} {a_post}".strip()
            tok_a = count_tokens(block_a)
        elif tok_b > tok_a:
            if b_post:
                next_post = _trim_last_unit(b_post)
                if next_post == b_post:
                    next_post = ""
                b_post = next_post
            elif b_pre:
                next_pre = _trim_first_unit(b_pre)
                if next_pre == b_pre:
                    next_pre = ""
                b_pre = next_pre
            else:
                break
            block_b = f"{b_pre} {needle_b} {b_post}".strip()
            tok_b = count_tokens(block_b)
        else:
            break

    t_a_pre = count_tokens(a_pre) if a_pre else 0
    t_a_post = count_tokens(a_post) if a_post else 0
    t_b_pre = count_tokens(b_pre) if b_pre else 0
    t_b_post = count_tokens(b_post) if b_post else 0

    context = f"{block_a}\n\n{block_b}" if order == "ab" else f"{block_b}\n\n{block_a}"

    meta = {
        "tokens_a": tok_a,
        "tokens_b": tok_b,
        "token_diff": abs(tok_a - tok_b),
        "pos_a_ratio": t_a_pre / max(1, t_a_pre + t_a_post),
        "pos_b_ratio": t_b_pre / max(1, t_b_pre + t_b_post),
    }
    return context, meta
