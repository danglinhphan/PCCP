"""Build V3 Clean Datasets & Repo Audit:
- outputs/v3/repo_audit.json
- Clean OOD-2 (N=240): strictly FLORES dev [0, 350), zero devtest/Wikinews overlap, zero 'conflict'/'冲突'
- Control A (non_conflict_distinct, c=0): eval N=300 (FLORES dev [350, 620)), train N=120 (FLORES dev [620, 750))
- Control B (surface_paraphrase_consistent vs true_conflict, N=300: 150 c=0 + 150 c=1, FLORES dev [750, 997))
- Steering val (N=120) & balanced test (N=300) slices from existing ID core prompts
"""
import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

from transformers import AutoTokenizer

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.build_full_prompts import (
    LANGUAGES,
    RELATIONS,
    WRAPPER_TEMPLATES,
    get_localized_relation_values,
)
from src.pccp.parity_builder import build_symmetric_haystack

TOKENIZER_MODELS = {
    "qwen3": "Qwen/Qwen3-4B",
    "gemma3": "unsloth/gemma-3-4b-it",
    "llama3": "unsloth/Llama-3.2-3B-Instruct",
    "ministral": "mistralai/Ministral-8B-Instruct-2410",
}

MODEL_ROSTER = {
    "qwen3_4b": {"hf_id": "Qwen/Qwen3-4B", "tok_key": "qwen3", "layers": 36, "hidden_size": 2560},
    "qwen3_8b": {"hf_id": "Qwen/Qwen3-8B", "tok_key": "qwen3", "layers": 36, "hidden_size": 4096},
    "gemma3_4b": {"hf_id": "unsloth/gemma-3-4b-it", "tok_key": "gemma3", "layers": 34, "hidden_size": 2560},
    "llama3_2_3b": {"hf_id": "unsloth/Llama-3.2-3B-Instruct", "tok_key": "llama3", "layers": 28, "hidden_size": 3072},
    "ministral_8b": {"hf_id": "mistralai/Ministral-8B-Instruct-2410", "tok_key": "ministral", "layers": 36, "hidden_size": 4096},
}

# Disjoint FLORES dev [0..997) bands
DEV_BANDS = {
    "ood2_clean": (0, 350),
    "control_A_eval": (350, 620),
    "control_A_train": (620, 750),
    "control_B": (750, 997),
}

# 20 verified parallel FLORES dev [0, 350) real-entity numeric facts (distinct events, zero 'conflict'/'冲突')
CLEAN_OOD2_FACTS: List[Dict[str, object]] = [
    {
        "flores_idx": 15, "val": "2016", "pert": "2012",
        "questions": {
            "eng_Latn": "In what year were the Panama Papers leaked to the press?",
            "swe_Latn": "Vilket år läcktes Panamadokumenten till pressen?",
            "deu_Latn": "In welchem Jahr wurden die Panama Papers an die Presse durchgestochen?",
            "rus_Cyrl": "В каком году документы Панамского архива попали в прессу?",
            "tur_Latn": "Panama Belgeleri basına hangi yılda sızdırıldı?",
            "cmn_Hans": "巴拿马文件是在哪一年被泄露给媒体的？",
        },
    },
    {
        "flores_idx": 27, "val": "2008", "pert": "2014",
        "questions": {
            "eng_Latn": "For which year's 400 Richest Americans list was Batten ranked 190th?",
            "swe_Latn": "Vilket års lista över USA:s 400 rikaste rankade Batten på plats 190?",
            "deu_Latn": "Für welches Jahr wurde Batten auf Platz 190 der Liste der 400 reichsten Amerikaner geführt?",
            "rus_Cyrl": "За какой год Баттен занял 190-е место в списке 400 богатейших американцев?",
            "tur_Latn": "Batten hangi yılın En Zengin 400 Amerikalı listesinde 190. sırada yer aldı?",
            "cmn_Hans": "巴滕在哪一年的美国400富豪榜上排名第190位？",
        },
    },
    {
        "flores_idx": 28, "val": "1950", "pert": "1962",
        "questions": {
            "eng_Latn": "In what year did he graduate from the College of Arts & Sciences of the University of Virginia?",
            "swe_Latn": "Vilket år tog han examen från College of Arts & Sciences vid University of Virginia?",
            "deu_Latn": "In welchem Jahr schloss er sein Studium am College of Arts & Sciences der University of Virginia ab?",
            "rus_Cyrl": "В каком году он окончил Колледж искусств и наук Виргинского университета?",
            "tur_Latn": "Virginia Üniversitesi Sanat ve Bilim Koleji'nden hangi yılda mezun oldu?",
            "cmn_Hans": "他是哪一年从弗吉尼亚大学文理学院毕业的？",
        },
    },
    {
        "flores_idx": 31, "val": "2008", "pert": "2004",
        "questions": {
            "eng_Latn": "In what year did Piquet Jr. crash in the Singapore Grand Prix?",
            "swe_Latn": "Vilket år kraschade Piquet Jr. i Singapores Grand Prix?",
            "deu_Latn": "In welchem Jahr verunglückte Piquet Jr. beim Großen Preis von Singapur?",
            "rus_Cyrl": "В каком году Пике-младший попал в аварию на Гран-при Сингапура?",
            "tur_Latn": "Piquet Jr. Singapur Grand Prix'sinde hangi yılda kaza yaptı?",
            "cmn_Hans": "小皮奎特是在哪一年的新加坡大奖赛上发生撞车事故的？",
        },
    },
    {
        "flores_idx": 45, "val": "1759", "pert": "1775",
        "questions": {
            "eng_Latn": "In what year did Arthur Guinness sign the lease for the St James' Gate Brewery?",
            "swe_Latn": "Vilket år tecknade Arthur Guinness kontraktet för bryggeriet vid St James' Gate?",
            "deu_Latn": "In welchem Jahr unterzeichnete Arthur Guinness den Pachtvertrag für die St James' Gate Brewery?",
            "rus_Cyrl": "В каком году Артур Гиннесс подписал договор аренды пивоварни Сент-Джеймс-Гейт?",
            "tur_Latn": "Arthur Guinness St James' Gate Bira Fabrikası'nın kira sözleşmesini hangi yılda imzaladı?",
            "cmn_Hans": "阿瑟·吉尼斯是在哪一年签署圣詹姆斯门酿酒厂租约的？",
        },
    },
    {
        "flores_idx": 59, "val": "1992", "pert": "1986",
        "questions": {
            "eng_Latn": "In what year did the war against the state claim the lives of Giovanni Falcone and Paolo Borsellino?",
            "swe_Latn": "Vilket år krävde kriget mot staten Giovanni Falcones och Paolo Borsellinos liv?",
            "deu_Latn": "In welchem Jahr forderte der Krieg gegen den Staat das Leben von Giovanni Falcone und Paolo Borsellino?",
            "rus_Cyrl": "В каком году погибли борцы с мафией Джованни Фальконе и Паоло Борселлино?",
            "tur_Latn": "Giovanni Falcone ve Paolo Borsellino hangi yılda hayatlarını kaybetti?",
            "cmn_Hans": "反黑手党斗士乔瓦尼·法尔科内和保罗·博尔塞利诺是在哪一年遇害的？",
        },
    },
    {
        "flores_idx": 106, "val": "1979", "pert": "1971",
        "questions": {
            "eng_Latn": "In what year did Iran's Islamic revolution take place according to the passage?",
            "swe_Latn": "Vilket år ägde den islamiska revolutionen i Iran rum enligt texten?",
            "deu_Latn": "In welchem Jahr fand laut Text die Islamische Revolution im Iran statt?",
            "rus_Cyrl": "В каком году, согласно тексту, произошла Исламская революция в Иране?",
            "tur_Latn": "Metne göre İran İslam Devrimi hangi yılda gerçekleşti?",
            "cmn_Hans": "根据文段，伊朗伊斯兰革命发生在哪一年？",
        },
    },
    {
        "flores_idx": 110, "val": "1969", "pert": "1974",
        "questions": {
            "eng_Latn": "In what year was the previous spacecraft return record set by Apollo X?",
            "swe_Latn": "Vilket år sattes det tidigare rekordet för återvändande rymdfarkoster av Apollo X?",
            "deu_Latn": "In welchem Jahr wurde der vorherige Rückkehrrekord durch Apollo X aufgestellt?",
            "rus_Cyrl": "В каком году был установлен предыдущий рекорд возвращения во время полета «Аполлона-10»?",
            "tur_Latn": "Apollo X dönüşündeki önceki uzay aracı rekoru hangi yılda kırılmıştı?",
            "cmn_Hans": "阿波罗十号返回创下的上一项最快返回地球纪录是在哪一年？",
        },
    },
    {
        "flores_idx": 124, "val": "1988", "pert": "1994",
        "questions": {
            "eng_Latn": "In what year did Heck and Johnson envision their news-parody publication at UW?",
            "swe_Latn": "Vilket år planerade Heck och Johnson sin nyhetsparodiska publikation vid UW?",
            "deu_Latn": "In welchem Jahr entwarfen Heck und Johnson an der UW die Idee zu ihrer Nachrichtenparodie?",
            "rus_Cyrl": "В каком году Хек и Джонсон задумали пародийное новостное издание в университете?",
            "tur_Latn": "Heck ve Johnson üniversitedeyken haber parodisi yayınını hangi yılda tasarladı?",
            "cmn_Hans": "赫克和约翰逊是在哪一年构想出这份讽刺新闻刊物的？",
        },
    },
    {
        "flores_idx": 148, "val": "2008", "pert": "2003",
        "questions": {
            "eng_Latn": "In what year was Northern Rock bank nationalised?",
            "swe_Latn": "Vilket år förstatligades banken Northern Rock?",
            "deu_Latn": "In welchem Jahr wurde die Bank Northern Rock verstaatlicht?",
            "rus_Cyrl": "В каком году был национализирован банк Northern Rock?",
            "tur_Latn": "Northern Rock bankası hangi yılda kamulaştırıldı?",
            "cmn_Hans": "诺森罗克银行是在哪一年被收归国有的？",
        },
    },
    {
        "flores_idx": 165, "val": "2008", "pert": "2005",
        "questions": {
            "eng_Latn": "In what year did the Mumbai attackers arrive via boat?",
            "swe_Latn": "Vilket år anlände angriparna i Bombay med båt?",
            "deu_Latn": "In welchem Jahr trafen die Angreifer von Mumbai per Boot ein?",
            "rus_Cyrl": "В каком году нападавшие в Мумбаи прибыли на лодке?",
            "tur_Latn": "Mumbai saldırganları tekneyle hangi yılda geldi?",
            "cmn_Hans": "孟买袭击者是在哪一年乘船抵达的？",
        },
    },
    {
        "flores_idx": 180, "val": "2013", "pert": "2010",
        "questions": {
            "eng_Latn": "In what year was Hall indicted along with 34 other education officials?",
            "swe_Latn": "Vilket år åtalades Hall tillsammans med 34 andra utbildningstjänstemän?",
            "deu_Latn": "In welchem Jahr wurde Hall zusammen mit 34 weiteren Bildungsbeamten angeklagt?",
            "rus_Cyrl": "В каком году Холлу и 34 другим чиновникам от образования были предъявлены обвинения?",
            "tur_Latn": "Hall diğer 34 eğitim yetkilisiyle birlikte hangi yılda suçlandı?",
            "cmn_Hans": "霍尔连同其他34名教育官员是在哪一年被起诉的？",
        },
    },
    {
        "flores_idx": 193, "val": "2006", "pert": "2002",
        "questions": {
            "eng_Latn": "In what year did Schumacher retire after winning seven championships?",
            "swe_Latn": "Vilket år drog sig Schumacher tillbaka efter sju mästerskapstitlar?",
            "deu_Latn": "In welchem Jahr trat Schumacher nach sieben Weltmeistertiteln zurück?",
            "rus_Cyrl": "В каком году Шумахер завершил карьеру после семи чемпионских титулов?",
            "tur_Latn": "Schumacher yedi şampiyonluğun ardından hangi yılda emekli oldu?",
            "cmn_Hans": "舒马赫在七次夺冠后是在哪一年退役的？",
        },
    },
    {
        "flores_idx": 216, "val": "2005", "pert": "1999",
        "questions": {
            "eng_Latn": "In what year were baseball and softball voted out of the Olympic Games?",
            "swe_Latn": "Vilket år röstades baseboll och softboll ut ur de olympiska spelen?",
            "deu_Latn": "In welchem Jahr wurden Baseball und Softball aus den Olympischen Spielen gestrichen?",
            "rus_Cyrl": "В каком году бейсбол и софтбол были исключены из программы Олимпийских игр?",
            "tur_Latn": "Beyzbol ve softbol hangi yılda Olimpiyat Oyunları programından çıkarıldı?",
            "cmn_Hans": "棒球和垒球是在哪一年被投票移出奥运会项目的？",
        },
    },
    {
        "flores_idx": 233, "val": "2007", "pert": "2001",
        "questions": {
            "eng_Latn": "In what year was Nadia born in Aleisk, Russia?",
            "swe_Latn": "Vilket år föddes Nadia i Alejsk i Ryssland?",
            "deu_Latn": "In welchem Jahr wurde Nadia in Aleisk, Russland, geboren?",
            "rus_Cyrl": "В каком году родилась Надя в городе Алейске?",
            "tur_Latn": "Nadia Rusya'nın Aleisk kentinde hangi yılda doğdu?",
            "cmn_Hans": "娜迪亚是哪一年在俄罗斯阿列伊斯克出生的？",
        },
    },
    {
        "flores_idx": 246, "val": "1947", "pert": "1956",
        "questions": {
            "eng_Latn": "In what year did Pakistan gain independence from British rule?",
            "swe_Latn": "Vilket år blev Pakistan självständigt från brittiskt styre?",
            "deu_Latn": "In welchem Jahr erlangte Pakistan die Unabhängigkeit von britischer Herrschaft?",
            "rus_Cyrl": "В каком году Пакистан получил независимость от британского правления?",
            "tur_Latn": "Pakistan İngiliz yönetiminden bağımsızlığını hangi yılda kazandı?",
            "cmn_Hans": "巴基斯坦是在哪一年脱离英国统治获得独立的？",
        },
    },
    {
        "flores_idx": 253, "val": "1965", "pert": "1968",
        "questions": {
            "eng_Latn": "In what year did he perform the first manned extravehicular activity (spacewalk)?",
            "swe_Latn": "Vilket år genomförde han den första bemannade rymdpromenaden?",
            "deu_Latn": "In welchem Jahr führte er den ersten bemannten Weltraumausstieg durch?",
            "rus_Cyrl": "В каком году он совершил первый выход человека в открытый космос?",
            "tur_Latn": "İlk insanlı uzay yürüyüşünü hangi yılda gerçekleştirdi?",
            "cmn_Hans": "他是在哪一年完成人类首次太空行走的？",
        },
    },
    {
        "flores_idx": 268, "val": "2003", "pert": "1997",
        "questions": {
            "eng_Latn": "In what year was the legislation enacted to curb unsolicited bulk e-mail?",
            "swe_Latn": "Vilket år antogs lagen för att stoppa oönskad massutskickad e-post?",
            "deu_Latn": "In welchem Jahr wurde das Gesetz zur Eindämmung unerwünschter Massen-E-Mails erlassen?",
            "rus_Cyrl": "В каком году был принят закон против массовой рассылки спама?",
            "tur_Latn": "İstenmeyen toplu e-postaları engellemeye yönelik yasa hangi yılda çıkarıldı?",
            "cmn_Hans": "遏制垃圾电子邮件的法规是在哪一年颁布的？",
        },
    },
    {
        "flores_idx": 269, "val": "2017", "pert": "2014",
        "questions": {
            "eng_Latn": "In what year did Jesus join Manchester City from Palmeiras?",
            "swe_Latn": "Vilket år gick Jesus till Manchester City från Palmeiras?",
            "deu_Latn": "In welchem Jahr wechselte Jesus von Palmeiras zu Manchester City?",
            "rus_Cyrl": "В каком году Жезус перешел в «Манчестер Сити» из «Палмейраса»?",
            "tur_Latn": "Jesus Palmeiras'tan Manchester City'ye hangi yılda transfer oldu?",
            "cmn_Hans": "热苏斯是哪一年从帕尔梅拉斯转会加盟曼城的？",
        },
    },
    {
        "flores_idx": 323, "val": "2010", "pert": "2015",
        "questions": {
            "eng_Latn": "In what year's Atlantic hurricane season did Tropical Storm Danielle form?",
            "swe_Latn": "Under vilket års atlantiska orkansäsong bildades den tropiska stormen Danielle?",
            "deu_Latn": "In der atlantischen Hurrikansaison welches Jahres bildete sich der Tropensturm Danielle?",
            "rus_Cyrl": "В сезоне атлантических ураганов какого года сформировался тропический шторм «Даниэль»?",
            "tur_Latn": "Tropikal Fırtına Danielle hangi yılın Atlantik kasırga sezonunda oluştu?",
            "cmn_Hans": "热带风暴丹妮尔是在哪一年的大西洋飓风季形成的？",
        },
    },
]

# Compatible distinct relation pairs for Control A (no contradiction between rel1 and rel2)
COMPATIBLE_REL_PAIRS: List[Tuple[str, str]] = [
    ("founded_year", "award_year"),
    ("headquarters_city", "primary_product"),
    ("founder_person", "employee_count"),
    ("founded_year", "headquarters_city"),
    ("award_year", "primary_product"),
    ("founder_person", "founded_year"),
]

# Paraphrased needle templates for Control B (c=0: same value via distinct surface realization; c=1: different values)
PARAPHRASE_NEEDLES_A: Dict[str, Dict[str, str]] = {
    "founded_year": {
        "eng_Latn": "The establishment of {ent} dates back to the year {val_surf}.",
        "swe_Latn": "Etableringen av {ent} skedde under år {val_surf}.",
        "deu_Latn": "Die Gründung von {ent} geht auf das Jahr {val_surf} zurück.",
        "rus_Cyrl": "История организации {ent} берет начало в {val_surf} году.",
        "tur_Latn": "{ent} kuruluşunun geçmişi {val_surf} yılına uzanmaktadır.",
        "cmn_Hans": "{ent}的创立时间可追溯至{val_surf}年。",
    },
    "employee_count": {
        "eng_Latn": "A workforce of {val_surf} staff members is employed at {ent}.",
        "swe_Latn": "En arbetsstyrka på {val_surf} personer arbetar hos {ent}.",
        "deu_Latn": "Eine Belegschaft von {val_surf} Beschäftigten arbeitet bei {ent}.",
        "rus_Cyrl": "Штат предприятия {ent} насчитывает {val_surf} человек.",
        "tur_Latn": "{ent} bünyesinde toplam {val_surf} personel görev yapmaktadır.",
        "cmn_Hans": "{ent}目前共有{val_surf}名在职员工。",
    },
    "headquarters_city": {
        "eng_Latn": "Corporate operations of {ent} are directed from its main office in {val_surf}.",
        "swe_Latn": "Verksamheten inom {ent} leds från huvudkontoret beläget i {val_surf}.",
        "deu_Latn": "Die Zentrale von {ent} befindet sich in der Stadt {val_surf}.",
        "rus_Cyrl": "Главный офис компании {ent} располагается в городе {val_surf}.",
        "tur_Latn": "{ent} şirketinin ana yönetim merkezi {val_surf} kentinde yer almaktadır.",
        "cmn_Hans": "{ent}的核心管理总部位于{val_surf}市。",
    },
}

PARAPHRASE_NEEDLES_B: Dict[str, Dict[str, str]] = {
    "founded_year": {
        "eng_Latn": "{ent} first opened its doors in {val_surf}.",
        "swe_Latn": "{ent} inledde sin verksamhet {val_surf}.",
        "deu_Latn": "{ent} nahm seinen Betrieb im Jahr {val_surf} auf.",
        "rus_Cyrl": "Фирма {ent} начала свою деятельность в {val_surf} году.",
        "tur_Latn": "{ent} ilk kez {val_surf} senesinde faaliyete geçti.",
        "cmn_Hans": "{ent}于{val_surf}年正式开启运营。",
    },
    "employee_count": {
        "eng_Latn": "{ent} currently maintains {val_surf} employees on its payroll.",
        "swe_Latn": "{ent} har för närvarande {val_surf} anställda i tjänst.",
        "deu_Latn": "{ent} führt derzeit {val_surf} Mitarbeiter auf seiner Gehaltsliste.",
        "rus_Cyrl": "В компании {ent} числится ровно {val_surf} работников.",
        "tur_Latn": "{ent} kadrosunda hâlihazırda {val_surf} çalışan bulundurmaktadır.",
        "cmn_Hans": "{ent}的在册员工人数为{val_surf}人。",
    },
    "headquarters_city": {
        "eng_Latn": "The global headquarters of {ent} is based in {val_surf}.",
        "swe_Latn": "Det globala sätet för {ent} ligger i {val_surf}.",
        "deu_Latn": "Der Hauptsitz von {ent} liegt in {val_surf}.",
        "rus_Cyrl": "Штаб-квартира {ent} размещена в {val_surf}.",
        "tur_Latn": "{ent} genel merkezi {val_surf} şehrinde bulunmaktadır.",
        "cmn_Hans": "{ent}的全球总部设于{val_surf}。",
    },
}

# Exact surface-distinct paraphrases for identical underlying values in Control B
SURFACE_PARAPHRASE_COUNTS: Dict[str, Tuple[Dict[str, str], Dict[str, str], str, str]] = {
    "120": (
        {"eng_Latn": "one hundred twenty", "swe_Latn": "etthundratjugo", "deu_Latn": "einhundertzwanzig", "rus_Cyrl": "сто двадцать", "tur_Latn": "yüz yirmi", "cmn_Hans": "一百二十"},
        {"eng_Latn": "480", "swe_Latn": "480", "deu_Latn": "480", "rus_Cyrl": "480", "tur_Latn": "480", "cmn_Hans": "480"},
        "120", "480",
    ),
    "250": (
        {"eng_Latn": "two hundred fifty", "swe_Latn": "tvåhundrafemtio", "deu_Latn": "zweihundertfünfzig", "rus_Cyrl": "двести пятьдесят", "tur_Latn": "iki yüz elli", "cmn_Hans": "二百五十"},
        {"eng_Latn": "890", "swe_Latn": "890", "deu_Latn": "890", "rus_Cyrl": "890", "tur_Latn": "890", "cmn_Hans": "890"},
        "250", "890",
    ),
    "310": (
        {"eng_Latn": "three hundred ten", "swe_Latn": "trehundratio", "deu_Latn": "dreihundertzehn", "rus_Cyrl": "триста десять", "tur_Latn": "üç yüz on", "cmn_Hans": "三百一十"},
        {"eng_Latn": "740", "swe_Latn": "740", "deu_Latn": "740", "rus_Cyrl": "740", "tur_Latn": "740", "cmn_Hans": "740"},
        "310", "740",
    ),
    "150": (
        {"eng_Latn": "one hundred fifty", "swe_Latn": "etthundrafemtio", "deu_Latn": "einhundertfünfzig", "rus_Cyrl": "сто пятьдесят", "tur_Latn": "yüz elli", "cmn_Hans": "一百五十"},
        {"eng_Latn": "530", "swe_Latn": "530", "deu_Latn": "530", "rus_Cyrl": "530", "tur_Latn": "530", "cmn_Hans": "530"},
        "150", "530",
    ),
}

YEAR_WORDS_ENG_DECADES = {
    1950: {"eng_Latn": "nineteen fifty", "swe_Latn": "nittonhundrafemtio", "deu_Latn": "neunzehnhundertfünfzig", "rus_Cyrl": "тысяча девятьсот пятидесятом", "tur_Latn": "bin dokuz yüz elli", "cmn_Hans": "一九五零"},
    1960: {"eng_Latn": "nineteen sixty", "swe_Latn": "nittonhundrasextio", "deu_Latn": "neunzehnhundertsechzig", "rus_Cyrl": "тысяча девятьсот шестидесятом", "tur_Latn": "bin dokuz yüz altmış", "cmn_Hans": "一九六零"},
    1970: {"eng_Latn": "nineteen seventy", "swe_Latn": "nittonhundrasjuttio", "deu_Latn": "neunzehnhundertsiebzig", "rus_Cyrl": "тысяча девятьсот семидесятом", "tur_Latn": "bin dokuz yüz yetmiş", "cmn_Hans": "一九七零"},
    1980: {"eng_Latn": "nineteen eighty", "swe_Latn": "nittonhundraåttio", "deu_Latn": "neunzehnhundertachtzig", "rus_Cyrl": "тысяча девятьсот восьмидесятом", "tur_Latn": "bin dokuz yüz seksen", "cmn_Hans": "一九八零"},
    1990: {"eng_Latn": "nineteen ninety", "swe_Latn": "nittonhundranittio", "deu_Latn": "neunzehnhundertneunzig", "rus_Cyrl": "тысяча девятьсот девяностом", "tur_Latn": "bin dokuz yüz doksan", "cmn_Hans": "一九九零"},
    2000: {"eng_Latn": "two thousand", "swe_Latn": "tvåtusen", "deu_Latn": "zweitausend", "rus_Cyrl": "двухтысячном", "tur_Latn": "iki bin", "cmn_Hans": "二零零零"},
}

CITY_SURFACE_VARIANTS = {
    "Zelvar": ("Zelvar City", "Korin"),
    "Maldor": ("Maldor Metro", "Vespera"),
    "Tarkon": ("Tarkon District", "Brelia"),
    "Solvik": ("Solvik Harbor", "Dravon"),
    "Nivara": ("Nivara Center", "Kaelen"),
    "Orvik": ("Orvik Town", "Talden"),
}


def _open_write_gz(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return gzip.open(path, "wt", encoding="utf-8")


def _open_read_gz(path: Path):
    return gzip.open(path, "rt", encoding="utf-8")


def load_flores_dev(data_dir: str = "data/raw/flores_plus") -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for lang in LANGUAGES:
        p = Path(data_dir) / f"{lang}_dev.jsonl"
        with p.open("r", encoding="utf-8") as f:
            out[lang] = [json.loads(line)["text"] for line in f if line.strip()]
    return out


def _is_clean_bg_sentence(sent: str) -> bool:
    low = sent.lower()
    return ("conflict" not in low) and ("冲突" not in sent) and ("矛盾" not in sent)


def _get_dev_bg_pool(flores_dev: Dict[str, List[str]], band_name: str, excluded_indices: Set[int], shift_seed: int) -> Dict[str, List[str]]:
    lo, hi = DEV_BANDS[band_name]
    pool: Dict[str, List[str]] = {}
    for lang in LANGUAGES:
        sents = [
            flores_dev[lang][i]
            for i in range(lo, min(hi, len(flores_dev[lang])))
            if i not in excluded_indices and _is_clean_bg_sentence(flores_dev[lang][i])
        ]
        sh = (shift_seed * 13) % max(1, len(sents))
        pool[lang] = sents[sh:] + sents[:sh]
    return pool


def _build_haystack_with_tolerance(pool_a: List[str], pool_b: List[str], na: str, nb: str, count_tok, target_len: int, order: str, seed_idx: int) -> Tuple[str, dict]:
    best_ctx, best_meta = "", {"token_diff": 999999}
    for shift in range(12):
        off_a = (seed_idx * 7 + shift) % max(1, len(pool_a))
        off_b = (seed_idx * 7 + shift * 3) % max(1, len(pool_b))
        rot_a = pool_a[off_a:] + pool_a[:off_a]
        rot_b = pool_b[off_b:] + pool_b[:off_b]
        ctx, meta = build_symmetric_haystack(
            rot_a, rot_b, na, nb, count_tok, target_len // 2, order=order, tolerance=5
        )
        if meta["token_diff"] < best_meta["token_diff"]:
            best_ctx, best_meta = ctx, meta
        if meta["token_diff"] <= 5:
            break
    return best_ctx, best_meta


def _gen_fresh_entities(prefix: str, n: int, excluded: Set[str]) -> List[Tuple[str, str, str]]:
    stems_a = ["Aven", "Bryn", "Cael", "Dorn", "Elvar", "Fyr", "Gald", "Hest", "Ivor", "Jarn", "Kael", "Lorn", "Myr", "Nyr", "Oren", "Pryd", "Quen", "Ryn", "Syr", "Thal"]
    stems_b = ["is", "or", "en", "ax", "um", "ik", "al", "on", "et", "ar", "ov", "an", "ed", "ul", "as", "ir"]
    out: List[Tuple[str, str, str]] = []
    idx = 0
    while len(out) < n:
        name = f"{prefix}{stems_a[idx % len(stems_a)]}{stems_b[(idx // len(stems_a)) % len(stems_b)]}"
        if idx >= len(stems_a) * len(stems_b):
            name = f"{name}{idx}"
        idx += 1
        if name in excluded:
            continue
        h = int(hashlib.sha256(f"{prefix}:{name}".encode()).hexdigest()[:8], 16)
        y1 = 1952 + (h % 35)
        y2 = y1 + 11 + ((h >> 8) % 24)
        out.append((name, str(y1), str(y2)))
    return out


def build_clean_ood2(flores_dev: Dict[str, List[str]], count_tok, target_len: int = 1000) -> List[dict]:
    fact_indices = {int(f["flores_idx"]) for f in CLEAN_OOD2_FACTS}
    prompts: List[dict] = []
    for f_idx, fact in enumerate(CLEAN_OOD2_FACTS):
        fl_i = int(fact["flores_idx"])
        val_orig = str(fact["val"])
        val_pert = str(fact["pert"])
        ent_id = f"clean_nat_dev_{fl_i}"
        questions = fact["questions"]
        bg_pool = _get_dev_bg_pool(flores_dev, "ood2_clean", fact_indices, f_idx)

        for l_idx, Lq in enumerate(LANGUAGES):
            other = LANGUAGES[(l_idx + 1 + (f_idx % (len(LANGUAGES) - 1))) % len(LANGUAGES)]
            la, lb = (Lq, other) if (f_idx + l_idx) % 2 == 0 else (other, Lq)
            order = "ab" if (f_idx + l_idx) % 2 == 0 else "ba"
            sent_a = flores_dev[la][fl_i]
            sent_b = flores_dev[lb][fl_i]
            q = questions[Lq]

            for c in (0, 1):
                if c == 0:
                    na, nb = sent_a, sent_b
                    va, vb = val_orig, val_orig
                else:
                    if (f_idx + l_idx) % 2 == 0:
                        na = sent_a
                        nb = sent_b.replace(val_orig, val_pert, 1)
                        va, vb = val_orig, val_pert
                    else:
                        na = sent_a.replace(val_orig, val_pert, 1)
                        nb = sent_b
                        va, vb = val_pert, val_orig
                ctx, meta = _build_haystack_with_tolerance(bg_pool[la], bg_pool[lb], na, nb, count_tok, target_len, order, f_idx * 6 + l_idx)
                meta["source"] = "flores_dev_clean_natural"
                meta["flores_idx"] = fl_i
                prompt = WRAPPER_TEMPLATES[Lq].format(context=ctx, question=q)
                prompts.append({
                    "sample_id": f"v3_ood2_{fl_i}_{la}_{lb}_L{target_len}_{order}_{Lq}_c{c}",
                    "entity_id": ent_id,
                    "split": "ood2_clean",
                    "domain": "natural_flores_dev",
                    "part_tag": "ood2_clean",
                    "relation": "natural_year",
                    "license": "CC-BY-SA-4.0",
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


def build_control_a(
    flores_dev: Dict[str, List[str]],
    count_tok,
    n_per_lang: int,
    band_name: str,
    prefix: str,
    excluded_ents: Set[str],
    target_len: int = 1000,
) -> List[dict]:
    """Control A (non_conflict_distinct, c=0): two compatible relations with DIFFERENT values on same entity."""
    n_total = n_per_lang * len(LANGUAGES)
    entities = _gen_fresh_entities(prefix, n_total, excluded_ents)
    prompts: List[dict] = []
    for e_idx, (ent, y1, y2) in enumerate(entities):
        Lq = LANGUAGES[e_idx % len(LANGUAGES)]
        other = LANGUAGES[(LANGUAGES.index(Lq) + 1 + (e_idx % 4)) % len(LANGUAGES)]
        la, lb = (Lq, other) if e_idx % 2 == 0 else (other, Lq)
        order = "ab" if e_idx % 2 == 0 else "ba"
        rel_q, rel_other = COMPATIBLE_REL_PAIRS[e_idx % len(COMPATIBLE_REL_PAIRS)]
        if e_idx % 2 == 1:
            rel_q, rel_other = rel_other, rel_q

        # Query asks rel_q; needle in la states rel_q, needle in lb states rel_other (with distinct values!)
        va_q, _, al_q, _ = get_localized_relation_values(rel_q, e_idx, y1, y2, la, lb, 0)
        # Ensure rel_other uses distinctly shifted value index so numbers/strings never coincide
        _, vb_o, _, al_o = get_localized_relation_values(rel_other, e_idx + 1, y1, y2, la, lb, 1)
        if e_idx % 2 == 0:
            na = RELATIONS[rel_q][la][0].format(ent=ent, val=va_q)
            nb = RELATIONS[rel_other][lb][0].format(ent=ent, val=vb_o)
        else:
            na = RELATIONS[rel_other][la][0].format(ent=ent, val=vb_o)
            nb = RELATIONS[rel_q][lb][0].format(ent=ent, val=va_q)
        q = RELATIONS[rel_q][Lq][1].format(ent=ent)

        bg_pool = _get_dev_bg_pool(flores_dev, band_name, set(), e_idx)
        ctx, meta = _build_haystack_with_tolerance(bg_pool[la], bg_pool[lb], na, nb, count_tok, target_len, order, e_idx)
        meta["rel_q"] = rel_q
        meta["rel_other"] = rel_other
        prompt = WRAPPER_TEMPLATES[Lq].format(context=ctx, question=q)
        prompts.append({
            "sample_id": f"{band_name}_{ent}_{rel_q}_{rel_other}_{la}_{lb}_{order}_{Lq}_c0",
            "entity_id": ent,
            "split": band_name,
            "domain": "flores_dev",
            "part_tag": band_name,
            "relation": rel_q,
            "relation_other": rel_other,
            "lang_a": la,
            "lang_b": lb,
            "Lq": Lq,
            "c": 0,
            "mode": "token_matched",
            "target_len": target_len,
            "order": order,
            "wrapper_mode": "native",
            "val_a": va_q,
            "val_b": va_q,
            "val_a_aliases": al_q,
            "val_b_aliases": al_q,
            "distinct_distractor_val": vb_o,
            "context": ctx,
            "question": q,
            "prompt": prompt,
            "meta": meta,
        })
    return prompts


def build_control_b(
    flores_dev: Dict[str, List[str]],
    count_tok,
    excluded_ents: Set[str],
    target_len: int = 1000,
    prefix: str = "CtrlB_",
) -> List[dict]:
    """Control B (N=300): 150 surface_paraphrase_consistent (c=0) vs 150 matched true_conflict (c=1)."""
    # 25 entities/lang x 6 langs = 150 entities; each entity yields c=0 and c=1 -> 300 prompts (or 25 c=0 + 25 c=1 per lang)
    n_ents = 150
    entities = _gen_fresh_entities(prefix, n_ents, excluded_ents)
    cnt_keys = list(SURFACE_PARAPHRASE_COUNTS.keys())
    yr_keys = sorted(YEAR_WORDS_ENG_DECADES.keys())
    city_keys = list(CITY_SURFACE_VARIANTS.keys())
    prompts: List[dict] = []

    for e_idx, (ent, _, _) in enumerate(entities):
        Lq = LANGUAGES[e_idx % len(LANGUAGES)]
        other = LANGUAGES[(LANGUAGES.index(Lq) + 1 + (e_idx % 4)) % len(LANGUAGES)]
        la, lb = (Lq, other) if e_idx % 2 == 0 else (other, Lq)
        order = "ab" if e_idx % 2 == 0 else "ba"
        mode_idx = e_idx % 3
        bg_pool = _get_dev_bg_pool(flores_dev, "control_B", set(), e_idx)

        for c in (0, 1):
            if mode_idx == 0:
                rel = "employee_count"
                ck = cnt_keys[(e_idx // 3) % len(cnt_keys)]
                word_map, alt_map, v_canon, v_alt = SURFACE_PARAPHRASE_COUNTS[ck]
                surf_a = word_map[la]
                surf_b = ck if c == 0 else alt_map[lb]
                va, vb = v_canon, (v_canon if c == 0 else v_alt)
                al_a = [v_canon, word_map[la], word_map[Lq]]
                al_b = al_a if c == 0 else [v_alt]
            elif mode_idx == 1:
                rel = "founded_year"
                yk = yr_keys[(e_idx // 3) % len(yr_keys)]
                yk_alt = yr_keys[((e_idx // 3) + 1) % len(yr_keys)]
                word_map = YEAR_WORDS_ENG_DECADES[yk]
                surf_a = word_map[la]
                surf_b = str(yk) if c == 0 else str(yk_alt)
                va, vb = str(yk), (str(yk) if c == 0 else str(yk_alt))
                al_a = [str(yk), word_map[la], word_map[Lq]]
                al_b = al_a if c == 0 else [str(yk_alt)]
            else:
                rel = "headquarters_city"
                ck = city_keys[(e_idx // 3) % len(city_keys)]
                c_surf, c_alt = CITY_SURFACE_VARIANTS[ck]
                surf_a = c_surf
                surf_b = ck if c == 0 else c_alt
                va, vb = ck, (ck if c == 0 else c_alt)
                al_a = [ck, c_surf]
                al_b = al_a if c == 0 else [c_alt]

            na = PARAPHRASE_NEEDLES_A[rel][la].format(ent=ent, val_surf=surf_a)
            nb = PARAPHRASE_NEEDLES_B[rel][lb].format(ent=ent, val_surf=surf_b)
            q = RELATIONS[rel][Lq][1].format(ent=ent)
            ctx, meta = _build_haystack_with_tolerance(bg_pool[la], bg_pool[lb], na, nb, count_tok, target_len, order, e_idx * 2 + c)
            prompt = WRAPPER_TEMPLATES[Lq].format(context=ctx, question=q)
            prompts.append({
                "sample_id": f"control_B_{ent}_{rel}_{la}_{lb}_{order}_{Lq}_c{c}",
                "entity_id": ent,
                "split": "control_B",
                "domain": "flores_dev",
                "part_tag": "control_B",
                "relation": rel,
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
                "val_a_aliases": list(dict.fromkeys(al_a)),
                "val_b_aliases": list(dict.fromkeys(al_b)),
                "context": ctx,
                "question": q,
                "prompt": prompt,
                "meta": meta,
            })
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="data/processed/v3")
    parser.add_argument("--audit-out", type=str, default="outputs/v3/repo_audit.json")
    parser.add_argument(
        "--unprefixed-controls",
        action="store_true",
        help="Generate Control A/B entities without CtrlAE_/CtrlAT_/CtrlB_ prefixes.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flores_dev = load_flores_dev()

    # Load existing ID and OOD-1 entities to guarantee strict disjointness
    excluded_ents: Set[str] = set()
    repo_audit = {
        "models": MODEL_ROSTER,
        "core_id_datasets": {},
        "v3_datasets": {},
    }

    for tok_key, hf_id in TOKENIZER_MODELS.items():
        print(f"[Build V3] Tokenizer={tok_key} ({hf_id})")
        tok = None
        for local_only in (True, False):
            try:
                tok = AutoTokenizer.from_pretrained(hf_id, fix_mistral_regex=True, trust_remote_code=True, local_files_only=local_only)
                break
            except TypeError:
                try:
                    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True, local_files_only=local_only)
                    break
                except (OSError, ValueError):
                    if not local_only:
                        raise
            except (OSError, ValueError):
                if not local_only:
                    raise
        count_tok = lambda s, _t=tok: len(_t.encode(s, add_special_tokens=False))

        # Audit ID dataset
        id_path = Path(f"data/processed/pccp_v2_{tok_key}.jsonl.gz")
        with _open_read_gz(id_path) as f:
            id_rows = [json.loads(line) for line in f if line.strip()]
        core_rows = [r for r in id_rows if r.get("part_tag") == "core"]
        for r in id_rows:
            excluded_ents.add(r["entity_id"])

        # Audit OOD-1
        ood_path = Path(f"data/processed/pccp_v2_ood_{tok_key}.jsonl.gz")
        with _open_read_gz(ood_path) as f:
            ood1_rows = [r for r in (json.loads(line) for line in f if line.strip()) if r.get("domain") == "wikinews" or r.get("part_tag") == "ood_wikinews"]
        for r in ood1_rows:
            excluded_ents.add(r["entity_id"])

        if tok_key == "qwen3":
            # Compute detailed repo audit on core structure
            tok_lens = [r["meta"]["tokens_a"] + r["meta"]["tokens_b"] for r in core_rows]
            pos_a = [r["meta"]["pos_a_ratio"] for r in core_rows]
            pos_b = [r["meta"]["pos_b_ratio"] for r in core_rows]
            same_ab = sum(1 for r in core_rows if r["lang_a"] == r["lang_b"])
            repo_audit["core_id_datasets"][tok_key] = {
                "n_total": len(id_rows),
                "n_core": len(core_rows),
                "splits": dict(Counter(r["split"] for r in core_rows)),
                "monolingual_pairs": same_ab,
                "cross_lingual_pairs": len(core_rows) - same_ab,
                "lq_matches_lang_a": sum(1 for r in core_rows if r["Lq"] == r["lang_a"]),
                "lq_matches_lang_b": sum(1 for r in core_rows if r["Lq"] == r["lang_b"]),
                "context_tokens_min_med_max": [min(tok_lens), sorted(tok_lens)[len(tok_lens) // 2], max(tok_lens)],
                "pos_a_ratio_mean": round(sum(pos_a) / len(pos_a), 4),
                "pos_b_ratio_mean": round(sum(pos_b) / len(pos_b), 4),
            }

        # Export OOD-1 clean copy + Clean OOD-2 + Control A + Control B + Steering slices
        tok_excluded = set(excluded_ents)
        ctrl_prefix_ae = "" if args.unprefixed_controls else "CtrlAE_"
        ctrl_prefix_at = "" if args.unprefixed_controls else "CtrlAT_"
        ctrl_prefix_b = "" if args.unprefixed_controls else "CtrlB_"
        ood2_rows = build_clean_ood2(flores_dev, count_tok)
        ctrl_a_eval = build_control_a(flores_dev, count_tok, 50, "control_A_eval", ctrl_prefix_ae, tok_excluded)
        tok_excluded.update(r["entity_id"] for r in ctrl_a_eval)
        ctrl_a_train = build_control_a(flores_dev, count_tok, 20, "control_A_train", ctrl_prefix_at, tok_excluded)
        tok_excluded.update(r["entity_id"] for r in ctrl_a_train)
        ctrl_b_rows = build_control_b(flores_dev, count_tok, tok_excluded, prefix=ctrl_prefix_b)

        # Steering val (120) and test (300 = 25 c=0 + 25 c=1 per lang from stratified_600)
        s600_ids = set(json.loads(Path("data/processed/stratified_600_test_ids.json").read_text())["sample_ids"])
        val_120 = [r for r in core_rows if r["split"] == "val"]
        s600_rows = [r for r in core_rows if r["sample_id"] in s600_ids]
        by_lang_ent: Dict[str, Dict[str, List[dict]]] = {l: {} for l in LANGUAGES}
        for r in s600_rows:
            by_lang_ent[r["Lq"]].setdefault(r["entity_id"], []).append(r)
        steer_test_300: List[dict] = []
        for l in LANGUAGES:
            for ent in list(by_lang_ent[l].keys())[:25]:
                steer_test_300.extend(by_lang_ent[l][ent])

        bundles = {
            f"v3_ood1_{tok_key}.jsonl.gz": ood1_rows,
            f"v3_ood2_clean_{tok_key}.jsonl.gz": ood2_rows,
            f"v3_control_a_eval_{tok_key}.jsonl.gz": ctrl_a_eval,
            f"v3_control_a_train_{tok_key}.jsonl.gz": ctrl_a_train,
            f"v3_control_b_{tok_key}.jsonl.gz": ctrl_b_rows,
            f"v3_steering_val_120_{tok_key}.jsonl.gz": val_120,
            f"v3_steering_test_300_{tok_key}.jsonl.gz": steer_test_300,
        }
        for fname, rows in bundles.items():
            with _open_write_gz(out_dir / fname) as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        repo_audit["v3_datasets"][tok_key] = {k: len(v) for k, v in bundles.items()}

    audit_path = Path(args.audit_out)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(repo_audit, indent=2), encoding="utf-8")
    print(f"Wrote V3 datasets -> {out_dir} and repo audit -> {audit_path}")


if __name__ == "__main__":
    main()
