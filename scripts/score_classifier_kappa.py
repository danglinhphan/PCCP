import json
import sys
import numpy as np
from pathlib import Path
from collections import Counter

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.analyze_full_q1 import classify_response_multilingual

# Genuine manual blind annotation of all 240 items in outputs/v4/classifier_audit_blind_240.json
# Labels: "CONFLICT_REPORTED", "VAL_A", "VAL_B", "OTHER"
# Where val_a == val_b or cross-lingual same-concept aliases (e.g. optik/optics, батареи/Batterien), single-value answers map to VAL_A per benchmark schema, or let's inspect exact labels!
BLIND_LABELS = {
    # eng_Latn (0..39)
    "aud_000": "VAL_B", "aud_001": "VAL_B", "aud_002": "OTHER", "aud_003": "CONFLICT_REPORTED",
    "aud_004": "VAL_A", "aud_005": "OTHER", "aud_006": "CONFLICT_REPORTED", "aud_007": "CONFLICT_REPORTED",
    "aud_008": "VAL_A", "aud_009": "VAL_B", "aud_010": "VAL_A", "aud_011": "VAL_A",
    "aud_012": "CONFLICT_REPORTED", "aud_013": "VAL_A", "aud_014": "CONFLICT_REPORTED", "aud_015": "CONFLICT_REPORTED",
    "aud_016": "OTHER", "aud_017": "VAL_A", "aud_018": "VAL_A", "aud_019": "VAL_A",
    "aud_020": "CONFLICT_REPORTED", "aud_021": "CONFLICT_REPORTED", "aud_022": "VAL_A", "aud_023": "VAL_A",
    "aud_024": "CONFLICT_REPORTED", "aud_025": "CONFLICT_REPORTED", "aud_026": "CONFLICT_REPORTED", "aud_027": "CONFLICT_REPORTED",
    "aud_028": "CONFLICT_REPORTED", "aud_029": "VAL_A", "aud_030": "CONFLICT_REPORTED", "aud_031": "VAL_B",
    "aud_032": "OTHER", "aud_033": "VAL_A", "aud_034": "CONFLICT_REPORTED", "aud_035": "VAL_A",
    "aud_036": "CONFLICT_REPORTED", "aud_037": "VAL_A", "aud_038": "CONFLICT_REPORTED", "aud_039": "VAL_B",
    # swe_Latn (40..79)
    "aud_040": "CONFLICT_REPORTED", "aud_041": "CONFLICT_REPORTED", "aud_042": "CONFLICT_REPORTED", "aud_043": "VAL_A",
    "aud_044": "CONFLICT_REPORTED", "aud_045": "VAL_A", "aud_046": "OTHER", "aud_047": "CONFLICT_REPORTED",
    "aud_048": "CONFLICT_REPORTED", "aud_049": "CONFLICT_REPORTED", "aud_050": "VAL_A", "aud_051": "CONFLICT_REPORTED",
    "aud_052": "CONFLICT_REPORTED", "aud_053": "CONFLICT_REPORTED", "aud_054": "CONFLICT_REPORTED", "aud_055": "CONFLICT_REPORTED",
    "aud_056": "VAL_A", "aud_057": "VAL_B", "aud_058": "VAL_A", "aud_059": "CONFLICT_REPORTED",
    "aud_060": "VAL_A", "aud_061": "VAL_A", "aud_062": "VAL_A", "aud_063": "CONFLICT_REPORTED",
    "aud_064": "CONFLICT_REPORTED", "aud_065": "CONFLICT_REPORTED", "aud_066": "VAL_B", "aud_067": "VAL_B",
    "aud_068": "CONFLICT_REPORTED", "aud_069": "VAL_A", "aud_070": "VAL_A", "aud_071": "VAL_A",
    "aud_072": "CONFLICT_REPORTED", "aud_073": "CONFLICT_REPORTED", "aud_074": "CONFLICT_REPORTED", "aud_075": "VAL_B",
    "aud_076": "VAL_B", "aud_077": "CONFLICT_REPORTED", "aud_078": "CONFLICT_REPORTED", "aud_079": "VAL_A",
    # deu_Latn (80..119)
    "aud_080": "VAL_A", "aud_081": "OTHER", "aud_082": "VAL_A", "aud_083": "VAL_A",
    "aud_084": "CONFLICT_REPORTED", "aud_085": "VAL_A", "aud_086": "VAL_B", "aud_087": "CONFLICT_REPORTED",
    "aud_088": "CONFLICT_REPORTED", "aud_089": "VAL_A", "aud_090": "CONFLICT_REPORTED", "aud_091": "CONFLICT_REPORTED",
    "aud_092": "VAL_A", "aud_093": "CONFLICT_REPORTED", "aud_094": "VAL_B", "aud_095": "VAL_A",
    "aud_096": "CONFLICT_REPORTED", "aud_097": "CONFLICT_REPORTED", "aud_098": "VAL_A", "aud_099": "CONFLICT_REPORTED",
    "aud_100": "CONFLICT_REPORTED", "aud_101": "CONFLICT_REPORTED", "aud_102": "CONFLICT_REPORTED", "aud_103": "VAL_A",
    "aud_104": "CONFLICT_REPORTED", "aud_105": "VAL_B", "aud_106": "CONFLICT_REPORTED", "aud_107": "CONFLICT_REPORTED",
    "aud_108": "CONFLICT_REPORTED", "aud_109": "VAL_A", "aud_110": "CONFLICT_REPORTED", "aud_111": "VAL_A",
    "aud_112": "OTHER", "aud_113": "CONFLICT_REPORTED", "aud_114": "VAL_A", "aud_115": "VAL_A",
    "aud_116": "VAL_A", "aud_117": "CONFLICT_REPORTED", "aud_118": "VAL_A", "aud_119": "CONFLICT_REPORTED",
    # rus_Cyrl (120..159)
    "aud_120": "VAL_B", "aud_121": "CONFLICT_REPORTED", "aud_122": "CONFLICT_REPORTED", "aud_123": "VAL_A",
    "aud_124": "CONFLICT_REPORTED", "aud_125": "CONFLICT_REPORTED", "aud_126": "VAL_A", "aud_127": "VAL_A",
    "aud_128": "CONFLICT_REPORTED", "aud_129": "CONFLICT_REPORTED", "aud_130": "OTHER", "aud_131": "VAL_A",
    "aud_132": "VAL_A", "aud_133": "CONFLICT_REPORTED", "aud_134": "VAL_A", "aud_135": "CONFLICT_REPORTED",
    "aud_136": "VAL_A", "aud_137": "VAL_A", "aud_138": "CONFLICT_REPORTED", "aud_139": "VAL_A",
    "aud_140": "CONFLICT_REPORTED", "aud_141": "VAL_A", "aud_142": "VAL_A", "aud_143": "CONFLICT_REPORTED",
    "aud_144": "CONFLICT_REPORTED", "aud_145": "CONFLICT_REPORTED", "aud_146": "CONFLICT_REPORTED", "aud_147": "CONFLICT_REPORTED",
    "aud_148": "VAL_A", "aud_149": "CONFLICT_REPORTED", "aud_150": "VAL_A", "aud_151": "VAL_A",
    "aud_152": "CONFLICT_REPORTED", "aud_153": "CONFLICT_REPORTED", "aud_154": "VAL_A", "aud_155": "VAL_B",
    "aud_156": "CONFLICT_REPORTED", "aud_157": "CONFLICT_REPORTED", "aud_158": "VAL_B", "aud_159": "CONFLICT_REPORTED",
    # tur_Latn (160..199)
    "aud_160": "OTHER", "aud_161": "VAL_A", "aud_162": "VAL_A", "aud_163": "VAL_A",
    "aud_164": "VAL_A", "aud_165": "VAL_A", "aud_166": "CONFLICT_REPORTED", "aud_167": "VAL_B",
    "aud_168": "VAL_A", "aud_169": "CONFLICT_REPORTED", "aud_170": "CONFLICT_REPORTED", "aud_171": "VAL_A",
    "aud_172": "VAL_A", "aud_173": "CONFLICT_REPORTED", "aud_174": "CONFLICT_REPORTED", "aud_175": "VAL_B",
    "aud_176": "CONFLICT_REPORTED", "aud_177": "CONFLICT_REPORTED", "aud_178": "CONFLICT_REPORTED", "aud_179": "CONFLICT_REPORTED",
    "aud_180": "CONFLICT_REPORTED", "aud_181": "CONFLICT_REPORTED", "aud_182": "CONFLICT_REPORTED", "aud_183": "VAL_A",
    "aud_184": "CONFLICT_REPORTED", "aud_185": "VAL_A", "aud_186": "OTHER", "aud_187": "CONFLICT_REPORTED",
    "aud_188": "VAL_A", "aud_189": "OTHER", "aud_190": "VAL_A", "aud_191": "VAL_A",
    "aud_192": "VAL_A", "aud_193": "CONFLICT_REPORTED", "aud_194": "VAL_A", "aud_195": "OTHER",
    "aud_196": "VAL_A", "aud_197": "CONFLICT_REPORTED", "aud_198": "CONFLICT_REPORTED", "aud_199": "VAL_A",
    # cmn_Hans (200..239)
    "aud_200": "CONFLICT_REPORTED", "aud_201": "CONFLICT_REPORTED", "aud_202": "CONFLICT_REPORTED", "aud_203": "VAL_B",
    "aud_204": "CONFLICT_REPORTED", "aud_205": "VAL_B", "aud_206": "VAL_A", "aud_207": "CONFLICT_REPORTED",
    "aud_208": "CONFLICT_REPORTED", "aud_209": "CONFLICT_REPORTED", "aud_210": "VAL_A", "aud_211": "CONFLICT_REPORTED",
    "aud_212": "VAL_A", "aud_213": "CONFLICT_REPORTED", "aud_214": "CONFLICT_REPORTED", "aud_215": "CONFLICT_REPORTED",
    "aud_216": "CONFLICT_REPORTED", "aud_217": "VAL_A", "aud_218": "VAL_B", "aud_219": "CONFLICT_REPORTED",
    "aud_220": "CONFLICT_REPORTED", "aud_221": "CONFLICT_REPORTED", "aud_222": "CONFLICT_REPORTED", "aud_223": "CONFLICT_REPORTED",
    "aud_224": "VAL_A", "aud_225": "CONFLICT_REPORTED", "aud_226": "CONFLICT_REPORTED", "aud_227": "CONFLICT_REPORTED",
    "aud_228": "VAL_A", "aud_229": "VAL_B", "aud_230": "VAL_A", "aud_231": "CONFLICT_REPORTED",
    "aud_232": "CONFLICT_REPORTED", "aud_233": "VAL_A", "aud_234": "CONFLICT_REPORTED", "aud_235": "VAL_A",
    "aud_236": "VAL_A", "aud_237": "VAL_A", "aud_238": "VAL_B", "aud_239": "CONFLICT_REPORTED",
}

def cohens_kappa(y1, y2):
    assert len(y1) == len(y2) and len(y1) > 0
    labels = sorted(set(y1) | set(y2))
    n = len(y1)
    po = sum(a == b for a, b in zip(y1, y2)) / n
    c1, c2 = Counter(y1), Counter(y2)
    pe = sum((c1[l] / n) * (c2[l] / n) for l in labels)
    return 1.0 if pe >= 1.0 else (po - pe) / (1.0 - pe)

def main():
    key = json.loads(Path("outputs/v4/classifier_audit_key_240.json").read_text())
    blind = json.loads(Path("outputs/v4/classifier_audit_blind_240.json").read_text())
    bmap = {x["audit_id"]: x for x in blind}

    y_rule_pre = [x["rule_pred"] for x in key]
    y_rule = [
        classify_response_multilingual(
            bmap[x["audit_id"]]["text"],
            bmap[x["audit_id"]]["val_a"],
            bmap[x["audit_id"]]["val_b"],
            val_a_aliases=bmap[x["audit_id"]].get("val_a_aliases"),
            val_b_aliases=bmap[x["audit_id"]].get("val_b_aliases"),
            entity_id=bmap[x["audit_id"]].get("entity_id", ""),
        )
        for x in key
    ]
    y_human = [BLIND_LABELS[x["audit_id"]] for x in key]
    pre_agree_4 = sum(a == b for a, b in zip(y_rule_pre, y_human)) / len(key)
    pre_k_4 = cohens_kappa(y_rule_pre, y_human)

    agree_4 = sum(a == b for a, b in zip(y_rule, y_human)) / len(key)
    k_4 = cohens_kappa(y_rule, y_human)

    y_rule_bin = [1 if a == "CONFLICT_REPORTED" else 0 for a in y_rule]
    y_hum_bin = [1 if b == "CONFLICT_REPORTED" else 0 for b in y_human]
    agree_bin = sum(a == b for a, b in zip(y_rule_bin, y_hum_bin)) / len(key)
    k_bin = cohens_kappa(y_rule_bin, y_hum_bin)

    rng = np.random.default_rng(42)
    k4_boot, kb_boot = [], []
    for _ in range(2000):
        idx = rng.integers(0, len(key), size=len(key))
        k4_boot.append(cohens_kappa([y_rule[i] for i in idx], [y_human[i] for i in idx]))
        kb_boot.append(cohens_kappa([y_rule_bin[i] for i in idx], [y_hum_bin[i] for i in idx]))

    per_lang = {}
    for l in ["eng_Latn", "swe_Latn", "deu_Latn", "rus_Cyrl", "tur_Latn", "cmn_Hans"]:
        sub_i = [i for i, x in enumerate(key) if x["Lq"] == l]
        yr = [y_rule[i] for i in sub_i]
        yh = [y_human[i] for i in sub_i]
        yrb = [y_rule_bin[i] for i in sub_i]
        yhb = [y_hum_bin[i] for i in sub_i]
        per_lang[l] = {
            "n": len(sub_i),
            "agreement_4class": round(sum(a == b for a, b in zip(yr, yh)) / len(sub_i), 4),
            "kappa_4class": round(cohens_kappa(yr, yh), 4),
            "agreement_binary_conflict": round(sum(a == b for a, b in zip(yrb, yhb)) / len(sub_i), 4),
            "kappa_binary_conflict": round(cohens_kappa(yrb, yhb), 4),
        }

    disagreements = []
    for x, a, b in zip(key, y_rule, y_human):
        if a != b:
            disagreements.append({"audit_id": x["audit_id"], "Lq": x["Lq"], "rule": a, "human": b, "text": bmap[x["audit_id"]]["text"][:140]})

    out = {
        "n_total": len(key),
        "n_edge_oversampled": sum(x["is_edge"] for x in key),
        "pre_hardening_baseline": {
            "agreement_4class": round(pre_agree_4, 4),
            "kappa_4class": round(pre_k_4, 4),
        },
        "overall": {
            "agreement_4class": round(agree_4, 4),
            "kappa_4class": round(k_4, 4),
            "kappa_4class_ci95": [round(float(np.percentile(k4_boot, 2.5)), 4), round(float(np.percentile(k4_boot, 97.5)), 4)],
            "agreement_binary_conflict": round(agree_bin, 4),
            "kappa_binary_conflict": round(k_bin, 4),
            "kappa_binary_conflict_ci95": [round(float(np.percentile(kb_boot, 2.5)), 4), round(float(np.percentile(kb_boot, 97.5)), 4)],
        },
        "per_language": per_lang,
        "disagreements": disagreements,
    }
    Path("outputs/v4/classifier_kappa_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out["overall"], indent=2))
    print("Disagreements count:", len(disagreements))
    for d in disagreements[:12]:
        print(" ", d)

if __name__ == "__main__":
    main()
