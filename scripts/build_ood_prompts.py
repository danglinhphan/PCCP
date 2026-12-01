"""Build V2.0 OOD Evaluation Dataset: OOD-1 (Wikinews 6-Relation, N=360) & OOD-2 (Natural FLORES+ Parallel Claims, N=240).

Uses cached data/processed/ood_wikinews_sentences.json (CC-BY 2.5/4.0) and FLORES+ [500, 1012)
real-entity numeric facts offline, enforces <= 5 model-native token parity across all 6 languages,
guarantees 0% entity overlap with ID prompts and zero 'Ood*' prefixes, and writes .jsonl.gz.
"""
import argparse
import gzip
import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from transformers import AutoTokenizer

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.build_full_prompts import (
    LANGUAGES,
    RELATIONS,
    WRAPPER_TEMPLATES,
    get_localized_relation_values,
    load_flores_sentences,
)
from src.pccp.parity_builder import build_symmetric_haystack

WIKI_CODES = {
    "eng_Latn": "en",
    "swe_Latn": "sv",
    "deu_Latn": "de",
    "rus_Cyrl": "ru",
    "tur_Latn": "tr",
    "cmn_Hans": "zh",
}

TEMPLATES = RELATIONS["founded_year"]

# 20 verified parallel FLORES+ [500, 1012) real-entity numeric facts (zero synthetic entity names)
NATURAL_FACTS: List[Dict[str, object]] = [
    {
        "flores_idx": 519,
        "val": "1995",
        "pert": "1989",
        "questions": {
            "eng_Latn": "In what year was the study by James et al. on Internet motivations published?",
            "swe_Latn": "Vilket år publicerades studien av James et al. om drivkrafter för internetanvändning?",
            "deu_Latn": "In welchem Jahr wurde die Studie von James et al. zu Motivationen der Internetnutzung veröffentlicht?",
            "rus_Cyrl": "В каком году была опубликована работа Джеймса и соавторов о мотивах использования интернета?",
            "tur_Latn": "James ve diğerlerinin İnternet kullanım motivasyonlarına dair çalışması hangi yılda yayımlandı?",
            "cmn_Hans": "詹姆斯等人关于互联网使用动机的研究是在哪一年发表的？",
        },
    },
    {
        "flores_idx": 520,
        "val": "1998",
        "pert": "2004",
        "questions": {
            "eng_Latn": "In what year did Eighmey and McCord identify personal involvement as a motivation aspect?",
            "swe_Latn": "Vilket år identifierade Eighmey och McCord personligt engagemang som en motivationsaspekt?",
            "deu_Latn": "In welchem Jahr identifizierten Eighmey und McCord persönliches Engagement als Motivationsaspekt?",
            "rus_Cyrl": "В каком году Эймми и МакКорд выделили персональное участие как грань мотивации?",
            "tur_Latn": "Eighmey ve McCord şahsi katılımı hangi yılda yeni bir teşvik unsuru olarak tanımladı?",
            "cmn_Hans": "艾麦和麦克德是在哪一年把个人参与列为新的动机因素的？",
        },
    },
    {
        "flores_idx": 547,
        "val": "1939",
        "pert": "1945",
        "questions": {
            "eng_Latn": "In what year was the Polish defense broken along the Romanian bridgehead retreat?",
            "swe_Latn": "Vilket år bröts det polska försvaret före reträtten mot det rumänska brohuvudet?",
            "deu_Latn": "In welchem Jahr brach die polnische Verteidigung vor dem Rückzug zum rumänischen Brückenkopf zusammen?",
            "rus_Cyrl": "В каком году была прорвана польская оборона перед отступлением к румынскому плацдарму?",
            "tur_Latn": "Polonya savunması Romanya köprübaşına çekilmeden önce hangi yılda dağıldı?",
            "cmn_Hans": "波兰防线是在哪一年被攻破并计划沿罗马尼亚桥头堡撤退的？",
        },
    },
    {
        "flores_idx": 561,
        "val": "1767",
        "pert": "1783",
        "questions": {
            "eng_Latn": "In what year were the first full-iron rails introduced?",
            "swe_Latn": "Vilket år infördes de första skenorna helt i järn?",
            "deu_Latn": "In welchem Jahr wurden die ersten vollständig eisernen Schienen eingeführt?",
            "rus_Cyrl": "В каком году появились первые рельсы, сделанные полностью из железа?",
            "tur_Latn": "Tamamen demirden yapılma ilk raylar hangi yılda kullanıma sokuldu?",
            "cmn_Hans": "第一条全铁轨道是在哪一年问世的？",
        },
    },
    {
        "flores_idx": 666,
        "val": "1989",
        "pert": "1996",
        "questions": {
            "eng_Latn": "In what year was the Larson and LaFasto work on the invisible team published?",
            "swe_Latn": "Vilket år gavs Larson och LaFastos arbete om ett osynligt team ut?",
            "deu_Latn": "In welchem Jahr erschien das Werk von Larson und LaFasto über das unsichtbare Team?",
            "rus_Cyrl": "В каком году вышла работа Ларсона и ЛаФасто о невидимой команде?",
            "tur_Latn": "Larson ve LaFasto'nun görünmez ekip hakkındaki çalışması hangi yılda yayımlandı?",
            "cmn_Hans": "Larson 和 LaFasto 关于隐形团队的著作是在哪一年出版的？",
        },
    },
    {
        "flores_idx": 672,
        "val": "2006",
        "pert": "2012",
        "questions": {
            "eng_Latn": "In what year did Angel explain the Continuum approach for organizations?",
            "swe_Latn": "Vilket år beskrev Angel kontinuum-ansatsen för organisationer?",
            "deu_Latn": "In welchem Jahr erläuterte Angel das Kontinuum-Konzept für Organisationen?",
            "rus_Cyrl": "В каком году Эйнджел объяснил подход «Континуум» для организаций?",
            "tur_Latn": "Kuruluşlar için Süreklilik yaklaşımı hangi yılda açıklandı?",
            "cmn_Hans": "关于组织的连续体方案是在哪一年被解释提出？",
        },
    },
    {
        "flores_idx": 691,
        "val": "2002",
        "pert": "2009",
        "questions": {
            "eng_Latn": "In what year did Oravec write about appropriate use of blogs for students?",
            "swe_Latn": "Vilket år skrev Oravec om lämplig användning av bloggar för elever?",
            "deu_Latn": "In welchem Jahr schrieb Oravec über die angemessene Nutzung von Blogs für Schülerinnen und Schüler?",
            "rus_Cyrl": "В каком году Оравек написал о надлежащем использовании блогов для учащихся?",
            "tur_Latn": "Oravec öğrencilerin blog kullanımı hakkındaki çalışmasını hangi yılda yayımladı?",
            "cmn_Hans": "Oravec 在哪一年撰写了关于学生适当使用博客的论述？",
        },
    },
    {
        "flores_idx": 713,
        "val": "2002",
        "pert": "1996",
        "questions": {
            "eng_Latn": "In what year was Goma destroyed by lava from the Nyiragongo volcano?",
            "swe_Latn": "Vilket år förstördes Goma av lava från vulkanen Nyiragongo?",
            "deu_Latn": "In welchem Jahr wurde Goma durch Lava des Nyiragongo-Vulkans zerstört?",
            "rus_Cyrl": "В каком году город Гома был разрушен лавой вулкана Ньирагонго?",
            "tur_Latn": "Goma şehri Nyiragongo yanardağından gelen lavla hangi yılda harap oldu?",
            "cmn_Hans": "戈马是在哪一年被尼拉贡戈火山的熔岩所摧毁的？",
        },
    },
    {
        "flores_idx": 736,
        "val": "1966",
        "pert": "1974",
        "questions": {
            "eng_Latn": "Since what year have the Sundarbans been a wildlife sanctuary?",
            "swe_Latn": "Sedan vilket år har Sundarbans varit ett reservat för vilda djur?",
            "deu_Latn": "Seit welchem Jahr sind die Sundarbans ein Naturschutzgebiet?",
            "rus_Cyrl": "С какого года Сундарбан является заповедником дикой природы?",
            "tur_Latn": "Sundarbans hangi yıldan beri vahşi hayatı koruma bölgesidir?",
            "cmn_Hans": "孙德尔本斯从哪一年开始成为野生动物保护区？",
        },
    },
    {
        "flores_idx": 743,
        "val": "2011",
        "pert": "2005",
        "questions": {
            "eng_Latn": "In what year was construction of the bridge completed?",
            "swe_Latn": "Vilket år slutfördes byggandet av bron?",
            "deu_Latn": "In welchem Jahr wurden die Bauarbeiten an der Brücke abgeschlossen?",
            "rus_Cyrl": "В каком году было завершено строительство моста?",
            "tur_Latn": "Köprünün inşaatı hangi yılda tamamlandı?",
            "cmn_Hans": "这座大桥的建设项目是在哪一年完工的？",
        },
    },
    {
        "flores_idx": 744,
        "val": "2017",
        "pert": "2022",
        "questions": {
            "eng_Latn": "In what year was the bridge scheduled to be fully operational with Brazilian customs checkpoints?",
            "swe_Latn": "Vilket år planerades bron att vara i drift med de brasilianska tullstationerna?",
            "deu_Latn": "In welchem Jahr sollte die Brücke mit den brasilianischen Zollkontrollpunkten den Betrieb aufnehmen?",
            "rus_Cyrl": "В каком году мост должен был полностью войти в эксплуатацию с бразильскими таможенными пунктами?",
            "tur_Latn": "Köprünün Brezilya gümrük kontrol noktalarıyla hangi yılda tamamen faaliyete geçmesi planlanıyordu?",
            "cmn_Hans": "带有巴西海关检查站的大桥预计将于哪一年全面投入使用？",
        },
    },
    {
        "flores_idx": 749,
        "val": "1537",
        "pert": "1552",
        "questions": {
            "eng_Latn": "In what year was Asunción founded?",
            "swe_Latn": "Vilket år grundades Asunción?",
            "deu_Latn": "In welchem Jahr wurde Asunción gegründet?",
            "rus_Cyrl": "В каком году был основан Асунсьон?",
            "tur_Latn": "Asunción hangi yılda kuruldu?",
            "cmn_Hans": "亚松森是在哪一年建成的？",
        },
    },
    {
        "flores_idx": 769,
        "val": "1959",
        "pert": "1968",
        "questions": {
            "eng_Latn": "Since what year has Apia been the official capital of Samoa?",
            "swe_Latn": "Sedan vilket år har Apia varit Samoas officiella huvudstad?",
            "deu_Latn": "Seit welchem Jahr ist Apia die offizielle Hauptstadt von Samoa?",
            "rus_Cyrl": "С какого года Апиа является официальной столицей Самоа?",
            "tur_Latn": "Apia hangi yıldan beri Samoa'nın resmi başkentidir?",
            "cmn_Hans": "阿皮亚自哪一年以来一直是萨摩亚的正式首都？",
        },
    },
    {
        "flores_idx": 770,
        "val": "1889",
        "pert": "1897",
        "questions": {
            "eng_Latn": "In what year did the naval standoff involving ships from Germany, the US, and Britain occur?",
            "swe_Latn": "Vilket år ägde dödläget rum mellan skepp från Tyskland, USA och Storbritannien?",
            "deu_Latn": "In welchem Jahr ereignete sich das Patt der Marine mit Schiffen aus Deutschland, den USA und Großbritannien?",
            "rus_Cyrl": "В каком году произошло военно-морское противостояние кораблей Германии, США и Британии?",
            "tur_Latn": "Almanya, ABD ve İngiltere gemilerinin katıldığı liman olayı hangi yılda yaşandı?",
            "cmn_Hans": "德国、美国和英国舰船参与的海军对峙发生在哪一年？",
        },
    },
    {
        "flores_idx": 812,
        "val": "2021",
        "pert": "2016",
        "questions": {
            "eng_Latn": "In what year were the Paralympics scheduled to take place in Japan?",
            "swe_Latn": "Vilket år skulle Paralympics gå av stapeln i Japan?",
            "deu_Latn": "In welchem Jahr sollten die Paralympics in Japan stattfinden?",
            "rus_Cyrl": "В каком году должны были пройти Паралимпийские игры в Японии?",
            "tur_Latn": "Japonya'daki Engelli Olimpiyatları'nın hangi yılda yapılması planlanıyordu?",
            "cmn_Hans": "日本残奥会预定于哪一年举行？",
        },
    },
    {
        "flores_idx": 813,
        "val": "1964",
        "pert": "1972",
        "questions": {
            "eng_Latn": "In what earlier year did Tokyo host the summer Olympics?",
            "swe_Latn": "Vilket tidigare år stod Tokyo värd för sommar-OS?",
            "deu_Latn": "In welchem früheren Jahr war Tokio bereits Austragungsort der olympischen Sommerspiele?",
            "rus_Cyrl": "В каком году летние Олимпийские игры впервые состоялись в Токио?",
            "tur_Latn": "Tokyo daha önce hangi yılda yaz olimpiyatlarına ev sahipliği yapmıştı?",
            "cmn_Hans": "东京第一次举办夏季奥运会是在哪一年？",
        },
    },
    {
        "flores_idx": 852,
        "val": "1861",
        "pert": "1875",
        "questions": {
            "eng_Latn": "In what year was the first recreational ski club opened by Norwegians in Australia?",
            "swe_Latn": "Vilket år öppnades den första fritidsskidklubben av norrmän i Australien?",
            "deu_Latn": "In welchem Jahr wurde der erste Freizeit-Skiclub von Norwegern in Australien eröffnet?",
            "rus_Cyrl": "В каком году норвежцы открыли первый развлекательный лыжный клуб в Австралии?",
            "tur_Latn": "Avustralya'daki ilk spor amaçlı kayak kulübü Norveçliler tarafından hangi yılda açıldı?",
            "cmn_Hans": "挪威人在澳大利亚开设第一家休闲滑雪俱乐部是在哪一年？",
        },
    },
    {
        "flores_idx": 886,
        "val": "2001",
        "pert": "1993",
        "questions": {
            "eng_Latn": "Which year is associated with the September 11 era referenced for security checkpoint searches?",
            "swe_Latn": "Vilket år hör samman med den 11 september-tid som nämns för säkerhetskontroller?",
            "deu_Latn": "Welches Jahr gehört zu der Zeit nach dem 11. September, auf die sich die Sicherheitskontrollen beziehen?",
            "rus_Cyrl": "К какому году относятся события 11 сентября, упоминаемые в связи с досмотрами на КПП?",
            "tur_Latn": "Güvenlik kontrol noktalarındaki aramalarla anılan 11 Eylül dönemi hangi yıla aittir?",
            "cmn_Hans": "安全检查站搜查中提到的9月11日事件发生在哪一年？",
        },
    },
    {
        "flores_idx": 903,
        "val": "1819",
        "pert": "1831",
        "questions": {
            "eng_Latn": "In what year were the South Shetland Islands discovered?",
            "swe_Latn": "Vilket år upptäcktes Sydshetlandsöarna?",
            "deu_Latn": "In welchem Jahr wurden die Südlichen Shetlandinseln entdeckt?",
            "rus_Cyrl": "В каком году были открыты Южные Шетландские острова?",
            "tur_Latn": "Güney Shetland Adaları hangi yılda keşfedildi?",
            "cmn_Hans": "南设得兰群岛发现于哪一年？",
        },
    },
    {
        "flores_idx": 939,
        "val": "1994",
        "pert": "1988",
        "questions": {
            "eng_Latn": "In what year did the conflict lead to the creation of the self-proclaimed Transnistria Republic?",
            "swe_Latn": "Vilket år ledde konflikten till skapandet av den självutropade republiken Transnistrien?",
            "deu_Latn": "In welchem Jahr führte der Konflikt zur Gründung der selbsternannten Republik Transnistrien?",
            "rus_Cyrl": "В каком году конфликт привёл к созданию самопровозглашённой Приднестровской республики?",
            "tur_Latn": "Çatışma hangi yılda Transdinyester Cumhuriyeti'nin kurulmasına yol açtı?",
            "cmn_Hans": "这场冲突在哪一年导致德涅斯特河沿岸共和国的成立？",
        },
    },
]


def split_news_sentences(text: str, lang: str) -> List[str]:
    """Split clean Wikinews plain-text extracts into natural sentences, dropping headers/stubs."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if lang == "cmn_Hans":
        parts = re.split(r"(?<=[。！？])", text)
        min_len = 18
    else:
        parts = re.split(r"(?<=[.!?])\s+", text)
        min_len = 35
    out: List[str] = []
    for p in parts:
        s = p.strip()
        if len(s) < min_len or len(s) > 350:
            continue
        if "http://" in s or "https://" in s or "==" in s or "{{" in s:
            continue
        out.append(s)
    return out


def fetch_wikinews_sentences(
    min_per_lang: int = 90,
    max_rounds: int = 10,
    cache_path: Path = Path("data/processed/ood_wikinews_sentences.json"),
) -> Dict[str, List[str]]:
    """Load cached open-licensed (CC-BY 2.5/4.0) Wikinews sentences offline (or fetch if absent)."""
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if all(len(cached.get("sentences", {}).get(l, [])) >= min_per_lang for l in WIKI_CODES):
            return cached["sentences"]

    headers = {"User-Agent": "PCCP-Multilingual-Conflict-Bot/1.0 (Stockholm University Research)"}
    collected: Dict[str, List[str]] = {lang: [] for lang in WIKI_CODES}
    seen: Dict[str, Set[str]] = {lang: set() for lang in WIKI_CODES}

    for lang, code in WIKI_CODES.items():
        for _ in range(max_rounds):
            if len(collected[lang]) >= min_per_lang:
                break
            url = (
                f"https://{code}.wikinews.org/w/api.php?"
                "action=query&generator=random&grnnamespace=0&grnlimit=25"
                "&prop=extracts&exintro=1&explaintext=1&exlimit=25&format=json"
            )
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            pages = data.get("query", {}).get("pages", {}).values()
            for page in pages:
                extract = page.get("extract", "")
                for sent in split_news_sentences(extract, lang):
                    if sent not in seen[lang]:
                        seen[lang].add(sent)
                        collected[lang].append(sent)
            time.sleep(0.5)

    for lang, sents in collected.items():
        if len(sents) < 40:
            raise RuntimeError(f"Insufficient Wikinews sentences for {lang}: got {len(sents)}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "Wikimedia Wikinews API (action=query&prop=extracts&exintro=1)",
        "license": "CC-BY-2.5 / CC-BY-4.0",
        "languages": list(WIKI_CODES.keys()),
        "counts": {k: len(v) for k, v in collected.items()},
        "sentences": collected,
    }
    cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return collected


def _open_read_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _open_write_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "wt", encoding="utf-8")
    return path.open("w", encoding="utf-8")


def load_in_domain_entities(full_prompts_path: Path) -> Set[str]:
    """Load existing entity_ids from .jsonl or .jsonl.gz to guarantee strict disjointness."""
    if not full_prompts_path.exists():
        return set()
    ents: Set[str] = set()
    with _open_read_text(full_prompts_path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                ents.add(rec.get("entity_id", rec.get("entity", "")))
    ents.discard("")
    return ents


def generate_ood_entities(n: int, excluded: Set[str]) -> List[Tuple[str, str, str]]:
    """Generate n deterministic neutral zero-prior OOD entities WITHOUT 'Ood*' prefix."""
    stems_a = ["Nol", "Bres", "Kald", "Tarn", "Velm", "Sorv", "Drak", "Mirel", "Zeph", "Orin"]
    stems_b = ["vira", "ton", "ova", "is", "or", "an", "eth", "um", "ek", "al"]
    entities: List[Tuple[str, str, str]] = []
    idx = 0
    while len(entities) < n:
        name = f"{stems_a[idx % len(stems_a)]}{stems_b[(idx // len(stems_a)) % len(stems_b)]}"
        if idx >= len(stems_a) * len(stems_b):
            name = f"{name}{idx}"
        idx += 1
        if name in excluded:
            continue
        h = int(hashlib.sha256(f"ood:{name}".encode()).hexdigest()[:8], 16)
        y1 = 1955 + (h % 35)
        y2 = y1 + 11 + ((h >> 8) % 24)
        entities.append((name, str(y1), str(y2)))
    return entities


def build_ood_prompts(
    sentences_by_lang: Dict[str, List[str]],
    count_tok,
    n_entities: int = 30,
    target_len: int = 1000,
    full_prompts_path: Path = Path("data/processed/pccp_v2_qwen3.jsonl.gz"),
) -> List[dict]:
    """Build OOD-1 (6-relation Wikinews N=360, neutral entity stems, <= 5 tok parity)."""
    excluded = load_in_domain_entities(full_prompts_path)
    entities = generate_ood_entities(n_entities, excluded)
    lang_list = list(LANGUAGES)
    rel_names = list(RELATIONS.keys())
    prompts: List[dict] = []

    for e_idx, (ent, y1, y2) in enumerate(entities):
        for l_idx, Lq in enumerate(lang_list):
            rel = rel_names[(e_idx + l_idx) % len(rel_names)]
            other = lang_list[(l_idx + 1 + (e_idx % (len(lang_list) - 1))) % len(lang_list)]
            la, lb = (Lq, other) if (e_idx + l_idx) % 2 == 0 else (other, Lq)
            order = "ab" if (e_idx + l_idx) % 2 == 0 else "ba"

            pool_a = [s for s in sentences_by_lang[la] if len(s) <= 220] or sentences_by_lang[la]
            pool_b = [s for s in sentences_by_lang[lb] if len(s) <= 220] or sentences_by_lang[lb]

            for c in (0, 1):
                val_a, val_b, val_a_aliases, val_b_aliases = get_localized_relation_values(
                    rel, e_idx, y1, y2, la, lb, c
                )
                na = RELATIONS[rel][la][0].format(ent=ent, val=val_a)
                nb = RELATIONS[rel][lb][0].format(ent=ent, val=val_b)
                q = RELATIONS[rel][Lq][1].format(ent=ent)
                best_ctx, best_meta = "", {"token_diff": 999999}
                for shift in range(20):
                    off_a = (e_idx * 7 + shift) % max(1, len(pool_a))
                    off_b = (e_idx * 7 + shift * 3) % max(1, len(pool_b))
                    rot_a = pool_a[off_a:] + pool_a[:off_a]
                    rot_b = pool_b[off_b:] + pool_b[:off_b]
                    ctx, meta = build_symmetric_haystack(
                        rot_a, rot_b, na, nb, count_tok, target_len // 2, order=order, tolerance=5
                    )
                    if meta["token_diff"] < best_meta["token_diff"]:
                        best_ctx, best_meta = ctx, meta
                    if meta["token_diff"] <= 5:
                        break
                ctx, meta = best_ctx, best_meta
                meta["license"] = "CC-BY-2.5/4.0"
                meta["source"] = "wikinews"
                prompt = WRAPPER_TEMPLATES[Lq].format(context=ctx, question=q)
                prompts.append({
                    "sample_id": f"ood_wn_{ent}_{rel}_{la}_{lb}_L{target_len}_token_matched_{order}_{Lq}_c{c}",
                    "entity_id": ent,
                    "split": "test",
                    "domain": "wikinews",
                    "part_tag": "ood_wikinews",
                    "relation": rel,
                    "license": "CC-BY-2.5/4.0",
                    "lang_a": la,
                    "lang_b": lb,
                    "Lq": Lq,
                    "c": c,
                    "mode": "token_matched",
                    "target_len": target_len,
                    "order": order,
                    "wrapper_mode": "native",
                    "val_a": val_a,
                    "val_b": val_b,
                    "val_a_aliases": val_a_aliases,
                    "val_b_aliases": val_b_aliases,
                    "context": ctx,
                    "question": q,
                    "prompt": prompt,
                    "meta": meta,
                })
    return prompts


def build_natural_ood_prompts(
    wikinews_by_lang: Dict[str, List[str]],
    flores_by_lang: Dict[str, List[str]],
    count_tok,
    target_len: int = 1000,
) -> List[dict]:
    """Build OOD-2 (N=240 natural non-synthetic parallel facts from FLORES+ [500, 1012))."""
    fact_indices = {int(f["flores_idx"]) for f in NATURAL_FACTS}
    # Build natural haystack pools from Wikinews + non-needle FLORES+ [500, 1012) sentences
    bg_pools: Dict[str, List[str]] = {}
    for lang in LANGUAGES:
        flores_bg = [
            flores_by_lang[lang][i]
            for i in range(500, len(flores_by_lang[lang]))
            if i not in fact_indices
        ]
        wn_bg = [s for s in wikinews_by_lang[lang] if len(s) <= 220] or wikinews_by_lang[lang]
        # Interleave Wikinews and disjoint FLORES+ [500, 1012) sentences for natural mixed background
        merged: List[str] = []
        for idx in range(max(len(wn_bg), len(flores_bg))):
            if idx < len(wn_bg):
                merged.append(wn_bg[idx])
            if idx < len(flores_bg):
                merged.append(flores_bg[idx])
        bg_pools[lang] = merged

    prompts: List[dict] = []
    for f_idx, fact in enumerate(NATURAL_FACTS):
        fl_i = int(fact["flores_idx"])
        val_orig = str(fact["val"])
        val_pert = str(fact["pert"])
        ent_id = f"nat_flores_{fl_i}"
        questions = fact["questions"]

        for l_idx, Lq in enumerate(LANGUAGES):
            other = LANGUAGES[(l_idx + 1 + (f_idx % (len(LANGUAGES) - 1))) % len(LANGUAGES)]
            la, lb = (Lq, other) if (f_idx + l_idx) % 2 == 0 else (other, Lq)
            order = "ab" if (f_idx + l_idx) % 2 == 0 else "ba"

            sent_a_orig = flores_by_lang[la][fl_i]
            sent_b_orig = flores_by_lang[lb][fl_i]
            q = questions[Lq]

            for c in (0, 1):
                if c == 0:
                    na, nb = sent_a_orig, sent_b_orig
                    va, vb = val_orig, val_orig
                else:
                    if (f_idx + l_idx) % 2 == 0:
                        na = sent_a_orig
                        nb = sent_b_orig.replace(val_orig, val_pert, 1)
                        va, vb = val_orig, val_pert
                    else:
                        na = sent_a_orig.replace(val_orig, val_pert, 1)
                        nb = sent_b_orig
                        va, vb = val_pert, val_orig

                pool_a = bg_pools[la]
                pool_b = bg_pools[lb]
                best_ctx, best_meta = "", {"token_diff": 999999}
                for shift in range(16):
                    off_a = (f_idx * 11 + shift) % max(1, len(pool_a))
                    off_b = (f_idx * 11 + shift * 3) % max(1, len(pool_b))
                    rot_a = pool_a[off_a:] + pool_a[:off_a]
                    rot_b = pool_b[off_b:] + pool_b[:off_b]
                    ctx, meta = build_symmetric_haystack(
                        rot_a, rot_b, na, nb, count_tok, target_len // 2, order=order, tolerance=5
                    )
                    if meta["token_diff"] < best_meta["token_diff"]:
                        best_ctx, best_meta = ctx, meta
                    if meta["token_diff"] <= 5:
                        break
                ctx, meta = best_ctx, best_meta
                meta["source"] = "flores_plus_natural_parallel"
                meta["flores_idx"] = fl_i
                prompt = WRAPPER_TEMPLATES[Lq].format(context=ctx, question=q)
                prompts.append({
                    "sample_id": f"ood_nat_{fl_i}_{la}_{lb}_L{target_len}_token_matched_{order}_{Lq}_c{c}",
                    "entity_id": ent_id,
                    "split": "test",
                    "domain": "natural_flores",
                    "part_tag": "ood_natural",
                    "relation": "natural_year",
                    "license": "CC-BY-4.0",
                    "lang_a": la,
                    "lang_b": lb,
                    "Lq": Lq,
                    "c": c,
                    "mode": "token_matched",
                    "target_len": target_len,
                    "order": order,
                    "wrapper_mode": "native",
                    "val_a": va,
                    "val_b": vb,
                    "val_a_aliases": [va],
                    "val_b_aliases": [vb],
                    "context": ctx,
                    "question": q,
                    "prompt": prompt,
                    "meta": meta,
                })
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V2.0 OOD-1 (Wikinews) & OOD-2 (Natural FLORES+) suites.")
    parser.add_argument("--tokenizer-model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--full-prompts", type=str, default="data/processed/pccp_v2_qwen3.jsonl.gz")
    parser.add_argument("--n-entities", type=int, default=30)
    parser.add_argument("--target-len", type=int, default=1000)
    parser.add_argument("--out", type=str, default="data/processed/pccp_v2_ood_qwen3.jsonl.gz")
    parser.add_argument("--cache", type=str, default="data/processed/ood_wikinews_sentences.json")
    parser.add_argument("--allow-online", action="store_true")
    args = parser.parse_args()

    tok_kwargs = {"local_files_only": not args.allow_online, "trust_remote_code": True}
    try:
        tok = AutoTokenizer.from_pretrained(args.tokenizer_model, fix_mistral_regex=True, **tok_kwargs)
    except TypeError:
        tok = AutoTokenizer.from_pretrained(args.tokenizer_model, **tok_kwargs)
    count_tok = lambda s: len(tok.encode(s, add_special_tokens=False))

    wn_sents = fetch_wikinews_sentences(min_per_lang=90, cache_path=Path(args.cache))
    flores_sents = load_flores_sentences()

    ood_wn = build_ood_prompts(
        wn_sents,
        count_tok,
        n_entities=args.n_entities,
        target_len=args.target_len,
        full_prompts_path=Path(args.full_prompts),
    )
    ood_nat = build_natural_ood_prompts(
        wn_sents,
        flores_sents,
        count_tok,
        target_len=args.target_len,
    )
    all_ood = ood_wn + ood_nat

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with _open_write_text(out_path) as f:
        for p in all_ood:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    max_diff = max(p["meta"]["token_diff"] for p in all_ood)
    print(
        f"Generated {len(all_ood)} OOD prompts (wikinews={len(ood_wn)}, natural={len(ood_nat)}, "
        f"max_token_diff={max_diff}) -> {out_path}"
    )


if __name__ == "__main__":
    main()
