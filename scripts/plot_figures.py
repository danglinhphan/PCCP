"""Generate 5 publication-grade vector figures (PDF) for PCCP V2.0 from audited JSONs ONLY."""
import json
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "grey": "#666666",
    "black": "#111111",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.2,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "pdf.fonttype": 42,
})

MODEL_SPECS = [
    ("Qwen3-4B", "Qwen3\n4B", "outputs/pccp_v2_qwen3_4b_bf16.json", PALETTE["vermillion"]),
    ("Qwen3-8B", "Qwen3\n8B", "outputs/pccp_v2_qwen3_8b_bf16.json", PALETTE["green"]),
    ("Gemma-3-4B-IT", "Gemma3\n4B", "outputs/pccp_v2_gemma3_4b_bf16.json", PALETTE["blue"]),
    ("Llama-3.2-3B", "Llama3.2\n3B", "outputs/pccp_v2_llama3_2_3b_bf16.json", PALETTE["orange"]),
    ("Ministral-8B", "Ministral\n8B", "outputs/pccp_v2_ministral_8b_bf16.json", PALETTE["purple"]),
]


def load_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def plot_fig1_token_fertility(
    audit_json: str = "outputs/token_fertility_audit.json",
    out_dir: str = "papers/figures",
) -> None:
    raw = load_json(audit_json)
    data = raw.get("models", raw)
    langs = ["eng", "cmn", "deu", "tur", "rus", "swe"]
    models = [m for m in ["qwen3", "gemma3", "llama3.1", "ministral", "glm4"] if m in data]
    labels = {"qwen3": "Qwen3", "gemma3": "Gemma3", "llama3.1": "Llama3.1", "ministral": "Ministral", "glm4": "GLM4"}
    colors = [PALETTE["vermillion"], PALETTE["blue"], PALETTE["orange"], PALETTE["purple"], PALETTE["green"]]

    x = np.arange(len(langs))
    width = 0.15
    fig, ax = plt.subplots(figsize=(6.8, 3.1))
    for i, m in enumerate(models):
        vals = [data[m]["fertility_ratio_vs_eng"][l] for l in langs]
        ax.bar(x + (i - (len(models) - 1) / 2) * width, vals, width, label=labels.get(m, m), color=colors[i], alpha=0.92)

    ax.axhline(1.0, color=PALETTE["black"], linestyle="--", linewidth=0.85, alpha=0.65)
    ax.annotate(
        "GLM4 CMN:\n0.946x",
        xy=(1.30, 0.946),
        xytext=(1.32, 1.54),
        ha="center",
        arrowprops=dict(arrowstyle="->", lw=0.85, color="#333333"),
        fontsize=6.8,
        color="#222222",
    )
    ax.annotate(
        "Qwen3 RUS:\n1.755x",
        xy=(3.70, 1.755),
        xytext=(4.35, 1.82),
        ha="center",
        arrowprops=dict(arrowstyle="->", lw=0.85, color="#333333"),
        fontsize=6.8,
        color="#222222",
    )
    ax.set_ylabel("Token Fertility Ratio vs. English")
    ax.set_title("Cross-Lingual Token Fertility Across 5 Tokenizers (1,012 FLORES+ Sentences)", pad=18)
    ax.set_xticks(x)
    ax.set_xticklabels([l.upper() for l in langs])
    ax.set_ylim(0.80, 1.95)
    ax.legend(frameon=False, ncol=len(models), loc="lower center", bbox_to_anchor=(0.5, 1.00))
    fig.tight_layout()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(out_dir) / "fig1_token_fertility.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_causal_parity_3mode(out_dir: str = "papers/figures") -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.4), sharey=True)
    data_cache = {name: load_json(path) for name, _, path, _ in MODEL_SPECS}
    y_base = np.arange(len(MODEL_SPECS))

    # Panels (a) and (b): 3-mode parity at 1k and 2.5k
    mode_specs = [
        ("sentence_matched", "Sentence-matched", -0.24, "o", PALETTE["sky"]),
        ("word_matched", "Word-matched (jieba)", 0.0, "s", PALETTE["orange"]),
        ("token_matched", "Token-matched (<=5 tok)", 0.24, "^", PALETTE["blue"]),
    ]
    for ax, (L, title) in zip(axes[:2], [("1000", "(a) H1 3-Mode Parity (1,000 tok)"), ("2500", "(b) H1 3-Mode Parity (2,500 tok)")]):
        for m_key, m_label, dy, marker, col in mode_specs:
            vals, lo_err, hi_err, ys = [], [], [], []
            for idx, (name, _, _, _) in enumerate(MODEL_SPECS):
                cell = data_cache[name]["matched_factorial_h1"][L][m_key]
                sb = cell["signed_bias_pp"]
                ci_lo, ci_hi = cell["signed_bias_ci95_pp"]
                vals.append(sb)
                lo_err.append(sb - ci_lo)
                hi_err.append(ci_hi - sb)
                ys.append(idx + dy)
            ax.errorbar(
                vals, ys, xerr=[lo_err, hi_err],
                fmt=marker, color=col, ecolor=col, capsize=2.5, markersize=4.8, linewidth=1.25, label=m_label
            )
        ax.axvline(0.0, color=PALETTE["black"], linestyle="--", linewidth=0.85, alpha=0.65)
        ax.set_xlabel("Signed Bias (pp, 95% Cluster CI)")
        ax.set_title(title)
        ax.set_xlim(-28, 42)
        ax.grid(axis="x", linestyle=":", alpha=0.3)

    axes[0].set_yticks(y_base)
    axes[0].set_yticklabels([m[0] for m in MODEL_SPECS])
    axes[0].set_ylim(-0.6, len(MODEL_SPECS) - 0.4)
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(1.05, 1.09), ncol=3, fontsize=6.8)

    # Panel (c): A10 wrapper priming shift (native vs english)
    ax = axes[2]
    wrap_specs = [
        ("native", "Native wrapper", -0.14, "D", PALETTE["green"]),
        ("english", "English wrapper", 0.14, "P", PALETTE["vermillion"]),
    ]
    for w_key, w_label, dy, marker, col in wrap_specs:
        vals, lo_err, hi_err, ys = [], [], [], []
        for idx, (name, _, _, _) in enumerate(MODEL_SPECS):
            w = data_cache[name]["wrapper_ablation_a10"][w_key]
            sb = w["signed_bias_pp"]
            ci_lo, ci_hi = w["signed_bias_ci95_pp"]
            vals.append(sb)
            lo_err.append(sb - ci_lo)
            hi_err.append(ci_hi - sb)
            ys.append(idx + dy)
        ax.errorbar(
            vals, ys, xerr=[lo_err, hi_err],
            fmt=marker, color=col, ecolor=col, capsize=2.8, markersize=5.0, linewidth=1.35, label=w_label
        )
    ax.axvline(0.0, color=PALETTE["black"], linestyle="--", linewidth=0.85, alpha=0.65)
    ax.set_xlabel("Signed Bias (pp, 95% Cluster CI)")
    ax.set_title("(c) A10 Wrapper Priming (n=60 pairs)")
    ax.set_xlim(-68, 35)
    ax.grid(axis="x", linestyle=":", alpha=0.3)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.09), ncol=2, fontsize=6.6)

    fig.tight_layout()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(out_dir) / "fig2_causal_parity_3mode.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_sota_uq_and_mechanistic_probes(out_dir: str = "papers/figures") -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6))
    data_cache = {name: load_json(path) for name, _, path, _ in MODEL_SPECS}
    short_names = [m[1] for m in MODEL_SPECS]
    x = np.arange(len(MODEL_SPECS))

    # Panel (a): Head-to-head SOTA UQ AUROC comparison on stratified_600 + B4 Probe (L/2, L)
    ax = axes[0]
    methods = [
        ("pccp_s_span", r"$S_{\mathrm{span}}$ (1-pass)", PALETTE["blue"], "bar"),
        ("pccp_s_seq", r"$S_{\mathrm{seq}}$ (unloc.)", PALETTE["sky"], "bar"),
        ("B1_sequence_mean_nll", "B1 Mean NLL", PALETTE["orange"], "bar"),
        ("B2_semantic_entropy_k5", "B2 Sem. Ent. (K=5)", PALETTE["vermillion"], "bar"),
        ("B3_verbalized_p_conflict", "B3 P(Conflict)", PALETTE["purple"], "bar"),
    ]
    w = 0.145
    for idx_m, (key, label, col, _) in enumerate(methods):
        vals = [data_cache[name]["sota_uq_baselines"][key]["auroc"] for name, _, _, _ in MODEL_SPECS]
        ax.bar(x + (idx_m - 2.0) * w, vals, width=w, color=col, alpha=0.90, label=label)

    # Overlay B4 best layer and L/2 vs L markers cleanly
    b4_l2 = [data_cache[name]["sota_uq_baselines"]["B4_linear_probes"]["layers"]["L_over_2"]["within_language_mean_auroc"] for name, _, _, _ in MODEL_SPECS]
    b4_l = [data_cache[name]["sota_uq_baselines"]["B4_linear_probes"]["layers"]["L"]["within_language_mean_auroc"] for name, _, _, _ in MODEL_SPECS]
    ax.plot(x - 0.10, b4_l2, "o", color=PALETTE["green"], markersize=5.2, markeredgecolor="white", markeredgewidth=0.6, label=r"B4 Probe ($\ell=L/2$)")
    ax.plot(x + 0.10, b4_l, "D", color=PALETTE["black"], markersize=4.6, markeredgecolor="white", markeredgewidth=0.6, label=r"B4 Probe ($\ell=L$)")
    ax.axhline(0.5, color=PALETTE["grey"], linestyle=":", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=7.0)
    ax.set_ylim(0.42, 1.15)
    ax.set_ylabel("Conflict Detection AUROC")
    ax.set_title(r"(a) SOTA UQ vs. B4 Probes ($N=600$)")
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=5.8, columnspacing=0.8, handletextpad=0.4)

    # Panel (b): Zero-shot B4 probe transfer (eng->non-eng) vs S_span AUROC & surface report rate across non-eng langs
    ax = axes[1]
    non_eng = ["cmn_Hans", "deu_Latn", "rus_Cyrl", "swe_Latn", "tur_Latn"]
    short_l = ["CMN", "DEU", "RUS", "SWE", "TUR"]
    xl = np.arange(len(non_eng))
    # Mean and range across 5 models: best-layer B4 zero-shot vs S_span vs eval c=1 surface report rate
    b4_zs_by_lang = {l: [] for l in non_eng}
    span_by_lang = {l: [] for l in non_eng}
    rep_by_lang = {l: [] for l in non_eng}
    for name, _, _, _ in MODEL_SPECS:
        d = data_cache[name]
        b4_layers = d["sota_uq_baselines"]["B4_linear_probes"]["layers"]
        # Pick best zero-shot layer per model (L for Qwen3, L/2 for others)
        best_lyr = "L" if b4_layers["L"]["zero_shot_mean_auroc"] >= b4_layers["L_over_2"]["zero_shot_mean_auroc"] else "L_over_2"
        zs_dict = b4_layers[best_lyr]["zero_shot_eng_to_non_eng"]
        per_lang = d["canonical_heldout_eval"]["per_language_breakdown"]
        for l in non_eng:
            b4_zs_by_lang[l].append(zs_dict[l]["auroc"])
            span_by_lang[l].append(per_lang[l]["canonical_test_auroc"])
            rep_by_lang[l].append(per_lang[l]["eval_c1_conflict_report_rate"])

    for idx_m, (name, _, _, col) in enumerate(MODEL_SPECS):
        d = data_cache[name]
        b4_layers = d["sota_uq_baselines"]["B4_linear_probes"]["layers"]
        best_lyr = "L" if b4_layers["L"]["zero_shot_mean_auroc"] >= b4_layers["L_over_2"]["zero_shot_mean_auroc"] else "L_over_2"
        zs_vals = [b4_layers[best_lyr]["zero_shot_eng_to_non_eng"][l]["auroc"] for l in non_eng]
        sp_vals = [d["canonical_heldout_eval"]["per_language_breakdown"][l]["canonical_test_auroc"] for l in non_eng]
        ax.plot(xl - 0.08, zs_vals, "o-", color=col, linewidth=1.1, markersize=3.8, alpha=0.9, label=name)
        ax.plot(xl + 0.08, sp_vals, "s--", color=col, linewidth=0.9, markersize=3.5, alpha=0.6)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    mean_rep = [np.mean(rep_by_lang[l]) * 100.0 for l in non_eng]
    ax2.bar(xl, mean_rep, width=0.38, color=PALETTE["grey"], alpha=0.22, label="Mean Surface Rep. (%)")
    ax2.set_ylabel("Mean Surface Report (%)", color=PALETTE["grey"])
    ax2.set_ylim(0, 48)
    ax.set_xticks(xl)
    ax.set_xticklabels(short_l)
    ax.set_ylim(0.36, 1.06)
    ax.set_ylabel("AUROC (Solid: B4 Zero-Shot; Dashed: $S_{\\mathrm{span}}$)")
    ax.set_title(r"(b) Zero-Shot eng $\to$ Non-eng vs. Silence")
    ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=5.7, columnspacing=0.6)

    # Panel (c): Per-relation S_span AUROC heatmap/grouped dots across 6 localized semantic relations
    ax = axes[2]
    rels = [
        ("founded_year", "Founded\nYear"),
        ("award_year", "Award\nYear"),
        ("employee_count", "Employee\nCount"),
        ("headquarters_city", "HQ\nCity"),
        ("founder_person", "Founder\nPerson"),
        ("primary_product", "Primary\nProduct"),
    ]
    xr = np.arange(len(rels))
    offsets = [-0.24, -0.12, 0.0, 0.12, 0.24]
    for off, (name, _, _, col) in zip(offsets, MODEL_SPECS):
        pr = data_cache[name]["per_relation_h1"]
        vals = [pr[r_key]["auroc_s_span"] for r_key, _ in rels]
        ax.plot(xr + off, vals, "o", color=col, markersize=4.8, alpha=0.92, label=name)
        ax.vlines(xr + off, 0.45, vals, color=col, linewidth=0.9, alpha=0.45)

    ax.axhline(0.5, color=PALETTE["grey"], linestyle=":", linewidth=0.8)
    ax.set_xticks(xr)
    ax.set_xticklabels([r[1] for r in rels], fontsize=6.6)
    ax.set_ylim(0.45, 1.02)
    ax.set_ylabel(r"$S_{\mathrm{span}}$ AUROC")
    ax.set_title("(c) Per-Relation AUROC (6 Relations)")
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=5.8, columnspacing=0.6)

    fig.tight_layout()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(out_dir) / "fig3_sota_uq_and_mechanistic_probes.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_conformal_shrinkage_and_ood(out_dir: str = "papers/figures") -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6))
    data_cache = {name: load_json(path) for name, _, path, _ in MODEL_SPECS}

    # Panel (a): Small-n_{L,1} learning curve on Ministral-8B & Qwen3-4B (or 5-model mean) showing Unpooled collapse <19
    ax = axes[0]
    ns = [5, 10, 15, 25, 50, 80]
    # Show 5-model mean non-conflict coverage for Unpooled vs W1 Sim-Shrinkage vs Global, plus shaded min-max band for W1
    unp_means, w1_means, glob_means, clust_means = [], [], [], []
    w1_mins, w1_maxs = [], []
    for idx_n in range(len(ns)):
        u_vals, w_vals, g_vals, c_vals = [], [], [], []
        for name, _, _, _ in MODEL_SPECS:
            row = data_cache[name]["small_n_learning_curve"]["alpha_0.05"][idx_n]
            u_vals.append(row["unpooled_exact"]["non_conflict_cov"])
            w_vals.append(row["w1_sim_shrinkage"]["non_conflict_cov"])
            g_vals.append(row["global_exact"]["non_conflict_cov"])
            c_vals.append(row["clustered_cp"]["non_conflict_cov"])
        unp_means.append(np.mean(u_vals))
        w1_means.append(np.mean(w_vals))
        w1_mins.append(np.min(w_vals))
        w1_maxs.append(np.max(w_vals))
        glob_means.append(np.mean(g_vals))
        clust_means.append(np.mean(c_vals))

    ax.axvspan(0, 19, color=PALETTE["vermillion"], alpha=0.08)
    ax.axvline(19, color=PALETTE["vermillion"], linestyle=":", linewidth=1.0)
    ax.axvline(61, color=PALETTE["grey"], linestyle="--", linewidth=0.9)
    ax.plot(ns, unp_means, "s-", color=PALETTE["blue"], linewidth=1.6, markersize=4.8, label="Exact Unpooled")
    ax.plot(ns, w1_means, "^-", color=PALETTE["green"], linewidth=1.8, markersize=5.2, label=r"$W_1$ Shrinkage")
    ax.fill_between(ns, w1_mins, w1_maxs, color=PALETTE["green"], alpha=0.14)
    ax.plot(ns, glob_means, "o--", color=PALETTE["vermillion"], linewidth=1.2, markersize=4.0, label="Global CRC")
    ax.plot(ns, clust_means, "d:", color=PALETTE["purple"], linewidth=1.2, markersize=4.0, label="Clustered CP")
    ax.annotate("Unpooled\n$+\\infty$ collapse\n($n<19$)", xy=(10, 0.0), xytext=(11.5, 0.21),
                ha="center", fontsize=6.4, color=PALETTE["vermillion"],
                arrowprops=dict(arrowstyle="->", lw=0.8, color=PALETTE["vermillion"]))
    ax.text(62.5, 0.235, r"$N^*=61$", fontsize=6.6, color="#333333")
    ax.set_xlabel(r"Per-Language Calibration $n_{L,1}$")
    ax.set_ylabel(r"Mean Non-Conflict Coverage ($\alpha=0.05$)")
    ax.set_title(r"(a) Small-$n_{L,1}$ Learning Curve (5-Model Mean)")
    ax.set_xlim(2, 84)
    ax.set_ylim(-0.015, 0.295)
    ax.legend(frameon=False, loc="lower right", fontsize=6.2)

    # Panel (b): Risk-Coverage Pareto frontier (alpha=0.05) comparing PCCP-Logit vs PCCP-Hidden (val_fit & split_cal_40_40)
    ax = axes[1]
    for name, _, _, col in MODEL_SPECS:
        d = data_cache[name]
        ex = d["exchangeable_unit_eval"]["alpha_sweep"][0]  # alpha=0.05
        # PCCP-Logit: Global (open circle), Clustered (open diamond), W1 Shrinkage (filled triangle)
        ax.scatter(ex["global_cov"], ex["global_worst_cbr"], marker="o", facecolors="none", edgecolors=col, s=34, linewidths=1.1)
        ax.scatter(ex["clustered_cp_cov"], ex["clustered_cp_worst_cbr"], marker="d", facecolors="none", edgecolors=col, s=34, linewidths=1.1)
        ax.scatter(ex["w1_sim_shrinkage_cov"], ex["w1_sim_shrinkage_worst_cbr"], marker="^", color=col, s=46)

        # PCCP-Hidden: pick best layer by val_fit AUROC
        ph = d["pccp_hidden_conformal"]["layers"]
        best_lyr = "L" if ph["L"]["val_fit"]["auroc_z_standardized"] >= ph["L_over_2"]["val_fit"]["auroc_z_standardized"] else "L_over_2"
        vf = ph[best_lyr]["val_fit"]["conformal"]["alpha_0.05"]["w1_sim_shrinkage"]
        sc = ph[best_lyr]["split_cal_40_40"]["conformal"]["alpha_0.05"]["w1_sim_shrinkage"]
        ax.scatter(vf["non_conflict_cov"], vf["worst_cbr"], marker="*", color=col, s=95, edgecolor=PALETTE["black"], linewidth=0.45, label=name)
        ax.scatter(sc["non_conflict_cov"], sc["worst_cbr"], marker="P", color=col, s=56, edgecolor=PALETTE["black"], linewidth=0.45)

    ax.axhline(0.05, color=PALETTE["black"], linestyle=":", linewidth=0.95)
    ax.axhline(0.07, color=PALETTE["grey"], linestyle="--", linewidth=0.85, alpha=0.85)
    ax.text(0.35, 0.044, r"Target $\alpha=0.05$", ha="center", va="top", fontsize=5.6, color=PALETTE["black"])
    ax.text(0.45, 0.074, r"$\alpha+0.02=0.07$", ha="center", va="bottom", fontsize=5.6, color=PALETTE["grey"])
    ax.set_xlabel("Non-Conflict Coverage (Higher Better)")
    ax.set_ylabel("Worst-Language CBR (Lower Better)")
    ax.set_xlim(0.02, 1.02)
    ax.set_ylim(0.01, 0.248)
    ax.set_title(r"(b) Risk-Coverage Frontier ($\alpha=0.05$)")
    leg_m = ax.legend(frameon=False, loc="upper right", fontsize=5.6, ncol=1, borderaxespad=0.3)
    ax.add_artist(leg_m)
    shape_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markeredgecolor="#333333", markerfacecolor="none", markersize=4.8, label="Logit: Global"),
        plt.Line2D([0], [0], marker="d", color="w", markeredgecolor="#333333", markerfacecolor="none", markersize=4.8, label="Logit: Clustered"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#333333", markersize=5.4, label=r"Logit: $W_1$ Shrink"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#333333", markeredgecolor="#111111", markersize=7.2, label="Hidden: val_fit (80/L)"),
        plt.Line2D([0], [0], marker="P", color="w", markerfacecolor="#333333", markeredgecolor="#111111", markersize=5.6, label="Hidden: split_40_40"),
    ]
    ax.legend(handles=shape_handles, frameon=False, loc="upper left", fontsize=5.4, borderaxespad=0.3)

    # Panel (c): Zero-shot OOD-1 (Wikinews n=30/lang) vs OOD-2 (Natural FLORES+ n=20/lang) worst-CBR at alpha=0.05 with Wilson 95% CI
    ax = axes[2]
    xm = np.arange(len(MODEL_SPECS))
    w1_vals, w1_lo, w1_hi = [], [], []
    w2_vals, w2_lo, w2_hi = [], [], []
    for name, _, _, _ in MODEL_SPECS:
        bs = data_cache[name]["canonical_heldout_eval"]["ood_eval"]["by_suite"]
        c1 = bs["wikinews"]["worst_cbr_alpha_0_05"]
        lo1, hi1 = wilson_ci(round(c1 * 30), 30)
        w1_vals.append(c1)
        w1_lo.append(c1 - lo1)
        w1_hi.append(hi1 - c1)

        c2 = bs["natural_flores"]["worst_cbr_alpha_0_05"]
        lo2, hi2 = wilson_ci(round(c2 * 20), 20)
        w2_vals.append(c2)
        w2_lo.append(c2 - lo2)
        w2_hi.append(hi2 - c2)

    ax.errorbar(xm - 0.14, w1_vals, yerr=[w1_lo, w1_hi], fmt="o", color=PALETTE["blue"], capsize=3.0, markersize=5.2, linewidth=1.3, label="OOD-1: Wikinews (n=30/L)")
    ax.errorbar(xm + 0.14, w2_vals, yerr=[w2_lo, w2_hi], fmt="s", color=PALETTE["vermillion"], capsize=3.0, markersize=5.0, linewidth=1.3, label="OOD-2: Nat. FLORES+ (n=20/L)")
    ax.axhline(0.05, color=PALETTE["black"], linestyle=":", linewidth=0.95, label=r"Nominal $\alpha=0.05$")
    ax.set_xticks(xm)
    ax.set_xticklabels([m[1] for m in MODEL_SPECS], fontsize=7.0)
    ax.set_ylim(-0.02, 0.65)
    ax.set_ylabel("Worst-Language CBR (Wilson 95% CI)")
    ax.set_title(r"(c) Zero-Shot OOD Transfer ($\alpha=0.05$)")
    ax.legend(frameon=False, loc="upper right", fontsize=6.0)

    fig.tight_layout()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(out_dir) / "fig4_conformal_shrinkage_and_ood.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_thinking_and_quantization(out_dir: str = "papers/figures") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.3))

    # Panel (a): A11 Unconfounded MLX 4-bit vs BF16 Parity (matched 420 slice, max_tokens=48)
    ax = axes[0]
    a11 = load_json("outputs/pccp_v2_a11_bf16_vs_4bit.json")
    metrics = [
        ("Llama3.2-3B\n$S_{\\mathrm{span}}$", a11["llama3_2_3b"]["bf16"]["s_span"]["auroc"], a11["llama3_2_3b"]["mlx_4bit"]["s_span"]["auroc"]),
        ("Llama3.2-3B\n$S_{\\mathrm{seq}}$", a11["llama3_2_3b"]["bf16"]["s_seq"]["auroc"], a11["llama3_2_3b"]["mlx_4bit"]["s_seq"]["auroc"]),
        ("Qwen3-4B\n$S_{\\mathrm{span}}$", a11["qwen3_4b"]["bf16"]["s_span"]["auroc"], a11["qwen3_4b"]["mlx_4bit"]["s_span"]["auroc"]),
        ("Qwen3-4B\n$S_{\\mathrm{seq}}$", a11["qwen3_4b"]["bf16"]["s_seq"]["auroc"], a11["qwen3_4b"]["mlx_4bit"]["s_seq"]["auroc"]),
        ("Llama3.2-3B\nc=1 Rep.", a11["llama3_2_3b"]["bf16"]["c1_conflict_report_rate_test"], a11["llama3_2_3b"]["mlx_4bit"]["c1_conflict_report_rate_test"]),
        ("Qwen3-4B\nc=1 Rep.", a11["qwen3_4b"]["bf16"]["c1_conflict_report_rate_test"], a11["qwen3_4b"]["mlx_4bit"]["c1_conflict_report_rate_test"]),
    ]
    x = np.arange(len(metrics))
    w = 0.34
    bf16_v = [m[1] for m in metrics]
    q4_v = [m[2] for m in metrics]
    ax.bar(x - w / 2, bf16_v, width=w, color=PALETTE["blue"], label="BF16 (Colab)")
    ax.bar(x + w / 2, q4_v, width=w, color=PALETTE["orange"], label="MLX 4-bit (M4)")
    for i, (b, q) in enumerate(zip(bf16_v, q4_v)):
        diff = q - b
        y_top = max(b, q) + 0.015
        ax.text(i, y_top, f"{diff:+.3f}" if i < 4 else f"{diff*100:+.1f}pp", ha="center", va="bottom", fontsize=6.1, color="#222222")
    ax.axvline(3.5, color=PALETTE["grey"], linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=6.4)
    ax.set_ylim(0.0, 0.82)
    ax.set_ylabel("AUROC (Left) / Report Rate (Right)")
    ax.set_title("(a) A11: Unconfounded BF16 vs. 4-bit (N=420)")
    ax.legend(frameon=False, loc="upper right", fontsize=6.6)

    # Panel (b): A9 Qwen3-4B <think> Ablation (N=600, n_c1=300)
    ax = axes[1]
    a9 = load_json("outputs/pccp_v2_qwen3_4b_bf16.json")["thinking_ablation_a9"]
    cats = ["Surface\nc=1 Report", "Trace\nMention", "Trace->Ans\nSuppress.", r"$S_{\mathrm{span}}$" + "\nAUROC"]
    xb = np.arange(len(cats))
    base_vals = [a9["base_c1_conflict_report_rate"], 0.0, 0.0, a9["base_s_span_auroc"]]
    think_vals = [a9["thinking_c1_conflict_report_rate"], a9["trace_conflict_mention_rate"], a9["trace_to_answer_suppression_rate"], a9["thinking_s_span_auroc"]]

    ax.bar(xb[0] - 0.17, base_vals[0], width=0.32, color=PALETTE["blue"], label="Base (think=False)")
    ax.bar(xb[0] + 0.17, think_vals[0], width=0.32, color=PALETTE["green"], label="<think> (think=True)")
    ax.bar(xb[1], think_vals[1], width=0.36, color=PALETTE["green"])
    ax.bar(xb[2], think_vals[2], width=0.36, color=PALETTE["vermillion"], label="Suppression Rate")
    ax.bar(xb[3] - 0.17, base_vals[3], width=0.32, color=PALETTE["blue"])
    ax.bar(xb[3] + 0.17, think_vals[3], width=0.32, color=PALETTE["green"])

    ax.text(xb[0] - 0.17, base_vals[0] + 0.02, f"{base_vals[0]*100:.1f}%", ha="center", va="bottom", fontsize=6.4)
    ax.text(xb[0] + 0.17, think_vals[0] + 0.02, f"{think_vals[0]*100:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.text(xb[1], think_vals[1] + 0.02, f"{think_vals[1]*100:.1f}%", ha="center", va="bottom", fontsize=6.4)
    ax.text(xb[2], think_vals[2] + 0.02, f"{think_vals[2]*100:.2f}%", ha="center", va="bottom", fontsize=6.4)
    ax.text(xb[3] - 0.17, base_vals[3] + 0.02, f"{base_vals[3]:.3f}", ha="center", va="bottom", fontsize=6.4)
    ax.text(xb[3] + 0.17, think_vals[3] + 0.02, f"{think_vals[3]:.3f}", ha="center", va="bottom", fontsize=6.4)

    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=6.8)
    ax.set_ylim(0.0, 1.09)
    ax.set_ylabel("Rate / AUROC")
    ax.set_title(r"(b) A9: Qwen3-4B <think> Ablation ($N=600$)")
    ax.legend(frameon=False, loc="upper right", fontsize=6.4)

    fig.tight_layout()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(out_dir) / "fig5_thinking_and_quantization.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_fig1_token_fertility()
    plot_fig2_causal_parity_3mode()
    plot_fig3_sota_uq_and_mechanistic_probes()
    plot_fig4_conformal_shrinkage_and_ood()
    plot_fig5_thinking_and_quantization()
    print("Generated all 5 V2.0 figures in papers/figures/")
