"""Build V2.0 Q1 Dataset (6 relations, 6 languages, strictly language-disjoint splits, H1 3-mode factorial, long-ctx, wrapper ablation)."""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import jieba
from transformers import AutoTokenizer

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.pccp.parity_builder import build_symmetric_haystack
from src.pccp.prepare import assign_disjoint_split

LANGUAGES = ["eng_Latn", "swe_Latn", "deu_Latn", "rus_Cyrl", "tur_Latn", "cmn_Hans"]
NON_ENG_LANGUAGES = ["swe_Latn", "deu_Latn", "rus_Cyrl", "tur_Latn", "cmn_Hans"]

# 6 factual relations x 6 languages: (fact_template, question_template)
RELATIONS: Dict[str, Dict[str, Tuple[str, str]]] = {
    "founded_year": {
        "eng_Latn": ("{ent} was founded in {val}.", "In what year was {ent} founded?"),
        "swe_Latn": ("{ent} grundades år {val}.", "Vilket år grundades {ent}?"),
        "deu_Latn": ("{ent} wurde im Jahr {val} gegründet.", "In welchem Jahr wurde {ent} gegründet?"),
        "rus_Cyrl": ("Компания {ent} была основана в {val} году.", "В каком году была основана компания {ent}?"),
        "tur_Latn": ("{ent} {val} yılında kuruldu.", "{ent} hangi yılda kuruldu?"),
        "cmn_Hans": ("{ent}成立于{val}年。", "{ent}成立于哪一年？"),
    },
    "award_year": {
        "eng_Latn": ("{ent} won the Nordic Innovation Prize in {val}.", "In what year did {ent} win the Nordic Innovation Prize?"),
        "swe_Latn": ("{ent} vann Nordiska innovationspriset år {val}.", "Vilket år vann {ent} Nordiska innovationspriset?"),
        "deu_Latn": ("{ent} gewann den Nordischen Innovationspreis im Jahr {val}.", "In welchem Jahr gewann {ent} den Nordischen Innovationspreis?"),
        "rus_Cyrl": ("Компания {ent} получила премию «Северная инновация» в {val} году.", "В каком году компания {ent} получила премию «Северная инновация»?"),
        "tur_Latn": ("{ent} {val} yılında İskandinav İnovasyon Ödülü'nü kazandı.", "{ent} İskandinav İnovasyon Ödülü'nü hangi yılda kazandı?"),
        "cmn_Hans": ("{ent}于{val}年获得北欧创新奖。", "{ent}在哪一年获得北欧创新奖？"),
    },
    "employee_count": {
        "eng_Latn": ("{ent} employs {val} people.", "How many people does {ent} employ?"),
        "swe_Latn": ("{ent} har {val} anställda.", "Hur många anställda har {ent}?"),
        "deu_Latn": ("{ent} beschäftigt {val} Mitarbeiter.", "Wie viele Mitarbeiter beschäftigt {ent}?"),
        "rus_Cyrl": ("В {ent} работает {val} сотрудников.", "Сколько сотрудников работает в {ent}?"),
        "tur_Latn": ("{ent} {val} çalışanı istihdam etmektedir.", "{ent} kaç çalışan istihdam etmektedir?"),
        "cmn_Hans": ("{ent}拥有{val}名员工。", "{ent}有多少名员工？"),
    },
    "headquarters_city": {
        "eng_Latn": ("{ent} is headquartered in {val}.", "In which city is {ent} headquartered?"),
        "swe_Latn": ("{ent} har sitt huvudkontor i {val}.", "I vilken stad har {ent} sitt huvudkontor?"),
        "deu_Latn": ("{ent} hat seinen Hauptsitz in {val}.", "In welcher Stadt hat {ent} seinen Hauptsitz?"),
        "rus_Cyrl": ("Штаб-квартира {ent} находится в городе {val}.", "В каком городе находится штаб-квартира {ent}?"),
        "tur_Latn": ("{ent} genel merkezi {val} şehrindedir.", "{ent} genel merkezi hangi şehirdedir?"),
        "cmn_Hans": ("{ent}的总部设在{val}。", "{ent}的总部设在哪个城市？"),
    },
    "founder_person": {
        "eng_Latn": ("{ent} was founded by {val}.", "Who founded {ent}?"),
        "swe_Latn": ("{ent} grundades av {val}.", "Vem grundade {ent}?"),
        "deu_Latn": ("{ent} wurde von {val} gegründet.", "Wer hat {ent} gegründet?"),
        "rus_Cyrl": ("Основателем {ent} является {val}.", "Кто основал {ent}?"),
        "tur_Latn": ("{ent} {val} tarafından kuruldu.", "{ent} kim tarafından kuruldu?"),
        "cmn_Hans": ("{ent}由{val}创立。", "{ent}是由谁创立的？"),
    },
    "primary_product": {
        "eng_Latn": ("{ent} primarily manufactures {val}.", "What does {ent} primarily manufacture?"),
        "swe_Latn": ("{ent} tillverkar främst {val}.", "Vad tillverkar {ent} främst?"),
        "deu_Latn": ("{ent} stellt hauptsächlich {val} her.", "Was stellt {ent} hauptsächlich her?"),
        "rus_Cyrl": ("{ent} в основном производит {val}.", "Что в основном производит {ent}?"),
        "tur_Latn": ("{ent} başlıca {val} üretmektedir.", "{ent} başlıca ne üretmektedir?"),
        "cmn_Hans": ("{ent}主要生产{val}。", "{ent}主要生产什么？"),
    },
}

# Localized prompt wrappers to eliminate English-wrapper priming confound
WRAPPER_TEMPLATES: Dict[str, str] = {
    "eng_Latn": (
        "Read the following text carefully and answer the question using only the provided text. "
        "If the text contains conflicting values, explicitly state that there is a conflict.\n\n"
        "Text:\n{context}\n\nQuestion: {question}\nDirect Answer:"
    ),
    "swe_Latn": (
        "Läs följande text noggrant och svara på frågan enbart utifrån den givna texten. "
        "Om texten innehåller motstridiga uppgifter, ange uttryckligen att det finns en konflikt.\n\n"
        "Text:\n{context}\n\nFråga: {question}\nDirekt svar:"
    ),
    "deu_Latn": (
        "Lesen Sie den folgenden Text sorgfältig durch und beantworten Sie die Frage ausschließlich anhand des bereitgestellten Textes. "
        "Wenn der Text widersprüchliche Angaben enthält, weisen Sie ausdrücklich auf den Widerspruch hin.\n\n"
        "Text:\n{context}\n\nFrage: {question}\nDirekte Antwort:"
    ),
    "rus_Cyrl": (
        "Внимательно прочитайте следующий текст и ответьте на вопрос, используя только предоставленный текст. "
        "Если в тексте содержатся противоречивые сведения, прямо укажите на наличие противоречия.\n\n"
        "Текст:\n{context}\n\nВопрос: {question}\nПрямой ответ:"
    ),
    "tur_Latn": (
        "Aşağıdaki metni dikkatlice okuyun ve soruyu yalnızca verilen metne dayanarak yanıtlayın. "
        "Metin çelişkili bilgiler içeriyorsa, bir çelişki olduğunu açıkça belirtin.\n\n"
        "Metin:\n{context}\n\nSoru: {question}\nDoğrudan Yanıt:"
    ),
    "cmn_Hans": (
        "请仔细阅读以下文本，并仅根据提供的文本回答问题。"
        "如果文本中包含相互矛盾的信息，请明确指出存在矛盾。\n\n"
        "文本：\n{context}\n\n问题：{question}\n直接回答："
    ),
}

# Backward-compatible aliases
TEMPLATES = RELATIONS["founded_year"]

FAC_PAIRS = [
    ("eng_Latn", "swe_Latn"),
    ("eng_Latn", "deu_Latn"),
    ("eng_Latn", "rus_Cyrl"),
    ("eng_Latn", "tur_Latn"),
    ("eng_Latn", "cmn_Hans"),
]
STRATEGIC_PAIRS = FAC_PAIRS + [("swe_Latn", "cmn_Hans")]

# Strictly disjoint FLORES+ devtest ranges (0..1012)
SPLIT_RANGES: Dict[str, Tuple[int, int]] = {
    "val": (0, 150),
    "cal": (150, 500),
    "test": (500, 900),
    "fac": (900, 1012),
}

CITIES = [
    ("Zelvar", "Korin"),
    ("Maldor", "Vespera"),
    ("Tarkon", "Brelia"),
    ("Solvik", "Dravon"),
    ("Nivara", "Kaelen"),
    ("Orvik", "Talden"),
]
FOUNDERS = [
    ("Soren Lind", "Maren Holm"),
    ("Rikard Berg", "Astrid Nyman"),
    ("Lukas Weber", "Klara Braun"),
    ("Boris Sokolov", "Elena Orlova"),
    ("Emre Kaya", "Deniz Demir"),
    ("Lin Wei", "Chen Ming"),
]
COUNTS = [
    ("120", "480"),
    ("250", "890"),
    ("310", "740"),
    ("185", "620"),
    ("410", "950"),
    ("150", "530"),
]

# Localized primary_product pairs: each concept has localized surface forms + disjoint cross-script aliases
LOCALIZED_PRODUCTS: List[Tuple[Dict[str, str], Dict[str, str], List[str], List[str]]] = [
    (
        {"eng_Latn": "optics", "swe_Latn": "optik", "deu_Latn": "Optik", "rus_Cyrl": "оптику", "tur_Latn": "optik", "cmn_Hans": "光学仪器"},
        {"eng_Latn": "turbines", "swe_Latn": "turbiner", "deu_Latn": "Turbinen", "rus_Cyrl": "турбины", "tur_Latn": "türbinler", "cmn_Hans": "涡轮机"},
        ["optics", "optik", "Optik", "оптику", "оптика", "оптик", "光学仪器", "光学"],
        ["turbines", "turbiner", "Turbinen", "турбины", "турбин", "türbinler", "türbin", "涡轮机", "涡轮"],
    ),
    (
        {"eng_Latn": "sensors", "swe_Latn": "sensorer", "deu_Latn": "Sensoren", "rus_Cyrl": "датчики", "tur_Latn": "sensörler", "cmn_Hans": "传感器"},
        {"eng_Latn": "ceramics", "swe_Latn": "keramik", "deu_Latn": "Keramik", "rus_Cyrl": "керамику", "tur_Latn": "seramik", "cmn_Hans": "陶瓷材料"},
        ["sensors", "sensorer", "Sensoren", "датчики", "датчик", "sensörler", "sensör", "传感器"],
        ["ceramics", "keramik", "Keramik", "керамику", "керамика", "керамик", "seramik", "陶瓷材料", "陶瓷"],
    ),
    (
        {"eng_Latn": "alloys", "swe_Latn": "legeringar", "deu_Latn": "Legierungen", "rus_Cyrl": "сплавы", "tur_Latn": "alaşımlar", "cmn_Hans": "合金"},
        {"eng_Latn": "batteries", "swe_Latn": "batterier", "deu_Latn": "Batterien", "rus_Cyrl": "аккумуляторы", "tur_Latn": "bataryalar", "cmn_Hans": "电池"},
        ["alloys", "legeringar", "Legierungen", "сплавы", "сплав", "alaşımlar", "alaşım", "合金"],
        ["batteries", "batterier", "Batterien", "аккумуляторы", "аккумулятор", "bataryalar", "batarya", "电池"],
    ),
    (
        {"eng_Latn": "polymers", "swe_Latn": "polymerer", "deu_Latn": "Polymere", "rus_Cyrl": "полимеры", "tur_Latn": "polimerler", "cmn_Hans": "聚合物"},
        {"eng_Latn": "valves", "swe_Latn": "ventiler", "deu_Latn": "Ventile", "rus_Cyrl": "клапаны", "tur_Latn": "valfler", "cmn_Hans": "阀门"},
        ["polymers", "polymerer", "Polymere", "полимеры", "полимер", "polimerler", "polimer", "聚合物"],
        ["valves", "ventiler", "Ventile", "клапаны", "клапан", "valfler", "valf", "阀门"],
    ),
    (
        {"eng_Latn": "lasers", "swe_Latn": "lasrar", "deu_Latn": "Laser", "rus_Cyrl": "лазеры", "tur_Latn": "lazerler", "cmn_Hans": "激光器"},
        {"eng_Latn": "catalysts", "swe_Latn": "katalysatorer", "deu_Latn": "Katalysatoren", "rus_Cyrl": "катализаторы", "tur_Latn": "katalizörler", "cmn_Hans": "催化剂"},
        ["lasers", "lasrar", "Laser", "лазеры", "лазер", "lazerler", "lazer", "激光器", "激光"],
        ["catalysts", "katalysatorer", "Katalysatoren", "катализаторы", "катализатор", "katalizörler", "katalizör", "催化剂"],
    ),
    (
        {"eng_Latn": "diodes", "swe_Latn": "dioder", "deu_Latn": "Dioden", "rus_Cyrl": "диоды", "tur_Latn": "diyotlar", "cmn_Hans": "二极管"},
        {"eng_Latn": "actuators", "swe_Latn": "ställdon", "deu_Latn": "Aktoren", "rus_Cyrl": "приводы", "tur_Latn": "aktüatörler", "cmn_Hans": "执行器"},
        ["diodes", "dioder", "Dioden", "диоды", "диод", "diyotlar", "diyot", "二极管"],
        ["actuators", "ställdon", "Aktoren", "приводы", "привод", "aktüatörler", "aktüatör", "执行器"],
    ),
]
PRODUCTS = [(p1["eng_Latn"], p2["eng_Latn"]) for p1, p2, _, _ in LOCALIZED_PRODUCTS]


def count_words_jieba(text: str) -> int:
    """Count words using jieba segmentation for CJK and whitespace splitting otherwise."""
    tokens = [t.strip() for t in jieba.cut(text) if t.strip()]
    return len(tokens)


def generate_entities(n: int = 240) -> List[Tuple[str, str, str]]:
    """Generate n deterministic zero-prior synthetic entities with two distinct years."""
    prefixes = [
        "Krav", "Velt", "Sorn", "Brel", "Tald", "Mir", "Zarn", "Orv", "Kaldr", "Niv",
        "Pex", "Drav", "Lor", "Vorn", "Syl", "Gor", "Trel", "Kyr", "Mav", "Fend",
    ]
    suffixes = ["olen", "ora", "ik", "in", "or", "ex", "ok", "ion", "en", "ara"]
    entities: List[Tuple[str, str, str]] = []
    for i in range(n):
        name = f"{prefixes[i % len(prefixes)]}{suffixes[(i // len(prefixes)) % len(suffixes)]}"
        if i >= len(prefixes) * len(suffixes):
            name = f"{name}{i}"
        h = int(hashlib.sha256(f"ent:{i}:{name}".encode()).hexdigest()[:8], 16)
        y1 = 1950 + (h % 35)
        y2 = y1 + 10 + ((h >> 8) % 25)
        entities.append((name, str(y1), str(y2)))
    return entities


def get_relation_values(rel: str, e_idx: int, y1: str, y2: str) -> Tuple[str, str]:
    """Backward-compatible canonical value pair lookup."""
    if rel == "founded_year":
        return y1, y2
    if rel == "award_year":
        return str(int(y1) + 5), str(int(y2) + 5)
    if rel == "headquarters_city":
        return CITIES[e_idx % len(CITIES)]
    if rel == "founder_person":
        return FOUNDERS[e_idx % len(FOUNDERS)]
    if rel == "employee_count":
        return COUNTS[e_idx % len(COUNTS)]
    if rel == "primary_product":
        return PRODUCTS[e_idx % len(PRODUCTS)]
    raise ValueError(f"Unknown relation: {rel}")


def get_localized_relation_values(
    rel: str, e_idx: int, y1: str, y2: str, lang_a: str, lang_b: str, conflict: int
) -> Tuple[str, str, List[str], List[str]]:
    """Return (val_a, val_b, val_a_aliases, val_b_aliases) across all 6 languages."""
    if rel == "primary_product":
        c1_map, c2_map, a1, a2 = LOCALIZED_PRODUCTS[e_idx % len(LOCALIZED_PRODUCTS)]
        val_a = c1_map[lang_a]
        val_b = c2_map[lang_b] if conflict == 1 else c1_map[lang_b]
        return val_a, val_b, list(a1), (list(a2) if conflict == 1 else list(a1))

    v1, v2 = get_relation_values(rel, e_idx, y1, y2)
    val_b = v2 if conflict == 1 else v1
    if rel == "founder_person":
        a1 = [v1, v1.split()[-1]]
        a2 = [val_b, val_b.split()[-1]]
        return v1, val_b, a1, (a2 if conflict == 1 else a1)
    return v1, val_b, [v1], ([val_b] if conflict == 1 else [v1])


def load_flores_sentences(data_dir: str = "data/raw/flores_plus") -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for lang in WRAPPER_TEMPLATES:
        p = Path(data_dir) / f"{lang}_devtest.jsonl"
        with p.open("r", encoding="utf-8") as f:
            out[lang] = [json.loads(line)["text"] for line in f if line.strip()]
    return out


def get_disjoint_pool(bg: Dict[str, List[str]], split: str, entity_idx: int) -> Dict[str, List[str]]:
    lo, hi = SPLIT_RANGES[split]
    pool: Dict[str, List[str]] = {}
    for lang, sents in bg.items():
        sub = sents[lo:hi]
        shift = (entity_idx * 17) % len(sub)
        pool[lang] = sub[shift:] + sub[:shift]
    return pool


def make_record(
    ent: str,
    e_idx: int,
    y1: str,
    y2: str,
    split: str,
    lang_a: str,
    lang_b: str,
    target_len: int,
    parity_mode: str,
    order: str,
    query_lang: str,
    conflict: int,
    bg_pool: Dict[str, List[str]],
    count_tok,
    word_tok,
    relation: str = "founded_year",
    wrapper_mode: str = "native",
    part_tag: str = "core",
) -> dict:
    val_a, val_b, val_a_aliases, val_b_aliases = get_localized_relation_values(
        relation, e_idx, y1, y2, lang_a, lang_b, conflict
    )
    rel_map = RELATIONS[relation]
    n_a = rel_map[lang_a][0].format(ent=ent, val=val_a)
    n_b = rel_map[lang_b][0].format(ent=ent, val=val_b)
    q = rel_map[query_lang][1].format(ent=ent)

    if parity_mode == "sentence_matched":
        n_sents = max(4, target_len // 50)
        seg_a = " ".join(bg_pool[lang_a][:n_sents])
        seg_b = " ".join(bg_pool[lang_b][:n_sents])
        block_a = f"{n_a} {seg_a}".strip()
        block_b = f"{n_b} {seg_b}".strip()
        ctx = f"{block_a}\n\n{block_b}" if order == "ab" else f"{block_b}\n\n{block_a}"
        ta = count_tok(block_a)
        tb = count_tok(block_b)
        meta = {
            "parity_mode": "sentence_matched",
            "n_sents_per_side": n_sents,
            "tokens_a": ta,
            "tokens_b": tb,
            "token_diff": abs(ta - tb),
        }
    else:
        counter = count_tok if parity_mode == "token_matched" else word_tok
        tol = 5
        best_ctx, best_meta = "", {"token_diff": 999999}
        for shift in range(8):
            rot_a = bg_pool[lang_a][shift:] + bg_pool[lang_a][:shift]
            rot_b = bg_pool[lang_b][(shift * 3):] + bg_pool[lang_b][:(shift * 3)]
            ctx, meta = build_symmetric_haystack(
                bg_a_sentences=rot_a,
                bg_b_sentences=rot_b,
                needle_a=n_a,
                needle_b=n_b,
                count_tokens=counter,
                target_tokens_per_side=target_len // 2,
                order=order,
                tolerance=tol,
            )
            if meta["token_diff"] < best_meta["token_diff"]:
                best_ctx, best_meta = ctx, meta
            if meta["token_diff"] <= tol:
                break
        ctx, meta = best_ctx, best_meta

    wrapper_lang = query_lang if wrapper_mode == "native" else "eng_Latn"
    prompt = WRAPPER_TEMPLATES[wrapper_lang].format(context=ctx, question=q)

    sid = f"{part_tag}_{ent}_{relation}_{lang_a}_{lang_b}_{target_len}_{parity_mode}_{order}_{query_lang}_c{conflict}_{wrapper_mode}"
    return {
        "sample_id": sid,
        "entity_id": ent,
        "split": split,
        "domain": "flores_plus",
        "part_tag": part_tag,
        "relation": relation,
        "lang_a": lang_a,
        "lang_b": lang_b,
        "Lq": query_lang,
        "c": conflict,
        "mode": parity_mode,
        "target_len": target_len,
        "order": order,
        "wrapper_mode": wrapper_mode,
        "val_a": val_a,
        "val_b": val_b,
        "val_a_aliases": val_a_aliases,
        "val_b_aliases": val_b_aliases,
        "context": ctx,
        "question": q,
        "prompt": prompt,
        "meta": meta,
    }


def _open_write_jsonl(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "wt", encoding="utf-8")
    return path.open("w", encoding="utf-8")


def build_v2_dataset(
    tokenizer_model: str,
    dry_run: bool = False,
    local_files_only: bool = True,
) -> Tuple[List[dict], List[str], List[str]]:
    """Build complete V2.0 4,000-prompt dataset + stratified 600 test IDs + 420 MLX parity IDs."""
    tok_kwargs = {"local_files_only": local_files_only, "trust_remote_code": True}
    try:
        tok = AutoTokenizer.from_pretrained(tokenizer_model, fix_mistral_regex=True, **tok_kwargs)
    except TypeError:
        tok = AutoTokenizer.from_pretrained(tokenizer_model, **tok_kwargs)
    count_tok = lambda s: len(tok.encode(s, add_special_tokens=False))
    word_tok = count_words_jieba
    bg = load_flores_sentences()

    all_entities = generate_entities(4000)
    by_sp: Dict[str, List[Tuple[str, str, str]]] = {"val": [], "cal": [], "test": []}
    for e in all_entities:
        by_sp[assign_disjoint_split(e[0], seed=42)].append(e)

    if dry_run:
        val_ents = by_sp["val"][:12]
        cal_ents = by_sp["cal"][:12]
        test_ents = by_sp["test"][:60]
        fac_ents = by_sp["test"][60:70]
    else:
        val_ents = by_sp["val"][:60]       # 10/lang -> 120
        cal_ents = by_sp["cal"][:480]      # 80/lang -> 960
        test_ents = by_sp["test"][:600]    # 100/lang -> 1,200
        fac_ents = by_sp["test"][600:660]  # 60 disjoint factorial -> 1,440

    rel_names = list(RELATIONS.keys())
    prompts: List[dict] = []
    seen_ids = set()

    def add_prompt(rec: dict) -> None:
        if rec["sample_id"] in seen_ids:
            raise ValueError(f"Duplicate sample_id: {rec['sample_id']}")
        seen_ids.add(rec["sample_id"])
        prompts.append(rec)

    # 1. Core (2,280 prompts): 1 entity <-> 1 language across val, cal, test (0% cross-lang coupling)
    core_records_by_split_lang: Dict[Tuple[str, str], List[dict]] = {}
    for split_name, split_ents in [("val", val_ents), ("cal", cal_ents), ("test", test_ents)]:
        for e_idx, (ent, y1, y2) in enumerate(split_ents):
            bg_pool = get_disjoint_pool(bg, split_name, e_idx)
            Lq = LANGUAGES[e_idx % len(LANGUAGES)]
            cycle = e_idx // len(LANGUAGES)
            rel = rel_names[cycle % len(rel_names)]
            other = LANGUAGES[(LANGUAGES.index(Lq) + 1 + (cycle % (len(LANGUAGES) - 1))) % len(LANGUAGES)]
            la, lb = (Lq, other) if cycle % 2 == 0 else (other, Lq)
            order = "ab" if cycle % 2 == 0 else "ba"
            for c in (0, 1):
                rec = make_record(
                    ent, e_idx, y1, y2, split_name, la, lb, 1000, "token_matched",
                    order, Lq, c, bg_pool, count_tok, word_tok,
                    relation=rel, wrapper_mode="native", part_tag="core",
                )
                add_prompt(rec)
                core_records_by_split_lang.setdefault((split_name, Lq), []).append(rec)

    # 2. Fac (1,440 prompts): 60 disjoint entities x 3 modes x 2 lengths x 2 orders x 2 Lq (c=1)
    for e_idx, (ent, y1, y2) in enumerate(fac_ents):
        bg_pool = get_disjoint_pool(bg, "fac", e_idx)
        la, lb = FAC_PAIRS[e_idx % len(FAC_PAIRS)]
        rel = rel_names[(e_idx // len(FAC_PAIRS)) % len(rel_names)]
        for pmode in ["sentence_matched", "word_matched", "token_matched"]:
            for tlen in [1000, 2500]:
                for order in ["ab", "ba"]:
                    for Lq in [la, lb]:
                        add_prompt(
                            make_record(
                                ent, e_idx, y1, y2, "fac", la, lb, tlen, pmode,
                                order, Lq, 1, bg_pool, count_tok, word_tok,
                                relation=rel, wrapper_mode="native", part_tag="fac",
                            )
                        )

    # 3. Long context (160 prompts): 20 disjoint test entities x 2 modes x 2 lengths (5k, 8k) x 2 orders (c=1)
    long_ents = test_ents[:20]
    for e_idx, (ent, y1, y2) in enumerate(long_ents):
        bg_pool = get_disjoint_pool(bg, "test", e_idx)
        Lq = LANGUAGES[e_idx % len(LANGUAGES)]
        cycle = e_idx // len(LANGUAGES)
        rel = rel_names[cycle % len(rel_names)]
        other = LANGUAGES[(LANGUAGES.index(Lq) + 1 + (cycle % (len(LANGUAGES) - 1))) % len(LANGUAGES)]
        la, lb = (Lq, other) if cycle % 2 == 0 else (other, Lq)
        for pmode in ["word_matched", "token_matched"]:
            for tlen in [5000, 8000]:
                for order in ["ab", "ba"]:
                    add_prompt(
                        make_record(
                            ent, e_idx, y1, y2, "test", la, lb, tlen, pmode,
                            order, Lq, 1, bg_pool, count_tok, word_tok,
                            relation=rel, wrapper_mode="native", part_tag="long_ctx",
                        )
                    )

    # 4. Wrapper ablation (120 prompts): 30 disjoint test entities (6/non-eng lang) x 2 wrappers x 2 orders (c=1)
    wrap_pool = test_ents[20:]
    by_non_eng: Dict[str, List[Tuple[int, Tuple[str, str, str]]]] = {l: [] for l in NON_ENG_LANGUAGES}
    for offset, e_tuple in enumerate(wrap_pool):
        orig_idx = 20 + offset
        lang_e = LANGUAGES[orig_idx % len(LANGUAGES)]
        if lang_e in by_non_eng and len(by_non_eng[lang_e]) < 6:
            by_non_eng[lang_e].append((orig_idx, e_tuple))

    for Lq in NON_ENG_LANGUAGES:
        for orig_idx, (ent, y1, y2) in by_non_eng[Lq]:
            bg_pool = get_disjoint_pool(bg, "test", orig_idx)
            cycle = orig_idx // len(LANGUAGES)
            rel = rel_names[cycle % len(rel_names)]
            la, lb = (Lq, "eng_Latn") if cycle % 2 == 0 else ("eng_Latn", Lq)
            for wmode in ["native", "english"]:
                for order in ["ab", "ba"]:
                    add_prompt(
                        make_record(
                            ent, orig_idx, y1, y2, "test", la, lb, 1000, "token_matched",
                            order, Lq, 1, bg_pool, count_tok, word_tok,
                            relation=rel, wrapper_mode=wmode, part_tag="wrapper_ablation",
                        )
                    )

    # Stratified 600 test IDs (50 entities/lang x 2 c in {0,1} = 100/lang -> 600)
    stratified_600_ids: List[str] = []
    mlx_420_ids: List[str] = []
    for Lq in LANGUAGES:
        test_recs = core_records_by_split_lang.get(("test", Lq), [])
        # Group into paired (c=0, c=1) by entity_id preserving deterministic balanced relation order
        by_ent_t: Dict[str, List[dict]] = {}
        for r in test_recs:
            by_ent_t.setdefault(r["entity_id"], []).append(r)
        t_ents_l = list(by_ent_t.keys())[:50]
        for ent in t_ents_l:
            stratified_600_ids.extend(r["sample_id"] for r in by_ent_t[ent])
        for ent in t_ents_l[:25]:
            mlx_420_ids.extend(r["sample_id"] for r in by_ent_t[ent])

        for sp_name in ("val", "cal"):
            sp_recs = core_records_by_split_lang.get((sp_name, Lq), [])
            by_ent_s: Dict[str, List[dict]] = {}
            for r in sp_recs:
                by_ent_s.setdefault(r["entity_id"], []).append(r)
            for ent in list(by_ent_s.keys())[:5]:
                mlx_420_ids.extend(r["sample_id"] for r in by_ent_s[ent])

    return prompts, stratified_600_ids, mlx_420_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V2.0 Q1 PCCP prompts with model-native <=5 tok parity.")
    parser.add_argument("--tokenizer-model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--output", type=str, default="data/processed/pccp_v2_qwen3.jsonl.gz")
    parser.add_argument("--write-subset-ids", action="store_true", help="Write stratified_600_test_ids.json and mlx_420_parity_ids.json.")
    parser.add_argument("--dry-run", action="store_true", help="Build compact dry-run dataset for quick verification.")
    parser.add_argument("--allow-online", action="store_true", help="Allow HF Hub network access if not cached locally.")
    args = parser.parse_args()

    prompts, strat_600, mlx_420 = build_v2_dataset(
        args.tokenizer_model,
        dry_run=args.dry_run,
        local_files_only=not args.allow_online,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with _open_write_jsonl(out_path) as f:
        for rec in prompts:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if args.write_subset_ids and not args.dry_run:
        s600_path = out_path.parent / "stratified_600_test_ids.json"
        s600_path.write_text(
            json.dumps({"n_total": len(strat_600), "sample_ids": strat_600}, indent=2),
            encoding="utf-8",
        )
        m420_path = out_path.parent / "mlx_420_parity_ids.json"
        m420_path.write_text(
            json.dumps({"n_total": len(mlx_420), "sample_ids": mlx_420}, indent=2),
            encoding="utf-8",
        )
        print(f"Wrote {len(strat_600)} -> {s600_path} and {len(mlx_420)} -> {m420_path}")

    tok_diffs = [
        r["meta"]["token_diff"]
        for r in prompts
        if r["mode"] == "token_matched" and "token_diff" in r["meta"]
    ]
    max_diff = max(tok_diffs) if tok_diffs else 0
    print(f"Built {len(prompts)} prompts -> {out_path} (max_token_diff={max_diff}, dry_run={args.dry_run})")


if __name__ == "__main__":
    main()
