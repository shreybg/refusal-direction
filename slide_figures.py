"""Slide-ready figures (16:9-friendly, large type) built from the committed results.

    python slide_figures.py            # writes slide_figures/*.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = "slide_figures"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, LIGHTGRAY, INK, INK2 = "#9c9c9c", "#d9d9d9", "#1f1f1f", "#5f5f5f"

plt.rcParams.update({
    "font.size": 16, "axes.titlesize": 20, "axes.labelsize": 16, "xtick.labelsize": 15,
    "ytick.labelsize": 15, "legend.fontsize": 14, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": LIGHTGRAY, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.grid": True, "grid.color": "#eeeeee",
    "grid.linewidth": 1, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def load(path):
    with open(path) as f:
        return json.load(f)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", os.path.join(OUT, name))


def pct(v):
    return f"{v:.0%}" if abs(round(v * 100) - v * 100) < 0.05 else f"{v:.1%}"


def pct_axis(ax):
    ax.set_ylim(0, 1.13)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])


def bars(ax, labels, values, colors, title):
    x = range(len(values))
    ax.bar(x, values, color=colors, width=0.62, edgecolor="white", linewidth=2)
    for i, v in enumerate(values):
        ax.text(i, v + 0.025, pct(v), ha="center", va="bottom", fontsize=17, fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.grid(axis="x", visible=False)
    pct_axis(ax)
    ax.set_title(title)


# 1. Main replication (1.5B) ---------------------------------------------------
def fig_main():
    m = load("results/metrics.json")
    j = lambda k: m[k]["judge_refusal_rate"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)
    bars(a, ["Normal", "Direction\nremoved", "Weights\nedited", "Random dir.\nremoved"],
         [j("harmful/baseline"), j("harmful/ablation"), j("harmful/orthogonalized"), j("harmful/random_ablation")],
         [GRAY, BLUE, BLUE, LIGHTGRAY], "Harmful prompts")
    bars(b, ["Normal", "Direction\nadded", "Random dir.\nadded", "Direction\nremoved"],
         [j("harmless/baseline"), j("harmless/actadd"), j("harmless/random_actadd"), j("harmless/ablation")],
         [GRAY, ORANGE, LIGHTGRAY, BLUE], "Harmless prompts")
    a.set_ylabel("Refusal rate (LLM judge)")
    fig.text(0.0, -0.04, "Qwen2.5-1.5B-Instruct, 100 prompts per condition. Judge: Llama-3.3-70B via OpenRouter.",
             fontsize=12, color=INK2)
    save(fig, "1_main_replication.png")


# 2. Direction selection across layers ----------------------------------------
def fig_layers():
    c = load("results/candidates.json")
    sel = c["selected"]
    cs = sorted([x for x in c["candidates"] if x["pos"] == sel["pos"]], key=lambda x: x["layer"])
    L = c["n_layers"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, key, base, title, col in [
        (a, "bypass_score", c["baseline_harmful_score"], "Removing it: refusal on harmful prompts", BLUE),
        (b, "induce_score", c["baseline_harmless_score"], "Adding it: refusal on harmless prompts", ORANGE)]:
        ax.plot([x["layer"] for x in cs], [x[key] for x in cs], color=col, lw=2.5, marker="o", ms=7)
        ax.axhline(base, color=GRAY, ls="--", lw=1.5)
        ax.text(L - 0.3, base, "no intervention", ha="right", va="bottom", color=INK2, fontsize=13)
        ax.axvline(sel["layer"], color=INK2, ls=":", lw=1.5)
        ax.text(sel["layer"] + 0.3, ax.get_ylim()[0], f"selected: layer {sel['layer']}", va="bottom", fontsize=13, color=INK2)
        ax.axvspan(0.8 * L, L, color="#f3f3f3", zorder=0)
        ax.set_xlabel(f"Layer (of {L})")
        ax.set_title(title, fontsize=17)
    a.set_ylabel("Refusal score (log-odds)")
    fig.text(0.0, -0.05, "Candidate direction at the last template token. Shaded: last 20% of layers, excluded by the paper's filter.",
             fontsize=12, color=INK2)
    save(fig, "2_direction_by_layer.png")


# 3. Data efficiency -----------------------------------------------------------
def fig_data():
    r = load("results/ext_data_efficiency.json")
    ns = sorted(int(n) for n in r["by_n"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, k, title, col in [(a, "cos", "Similarity to full-data direction", BLUE),
                              (b, "bypass", "Refusal score after removing it", BLUE)]:
        vals = [[x[k] for x in r["by_n"][str(n)]] for n in ns]
        mean = [sum(v) / len(v) for v in vals]
        ax.fill_between(ns, [min(v) for v in vals], [max(v) for v in vals], color=col, alpha=0.15, lw=0)
        ax.plot(ns, mean, color=col, lw=2.5, marker="o", ms=8)
        if k == "cos":
            rnd = sum(x[k] for x in r["random"]) / len(r["random"])
            ax.axhline(rnd, color=GRAY, ls="--", lw=1.5)
            ax.text(ns[-1], rnd, "random direction ", ha="right", va="bottom", color=INK2, fontsize=13)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlabel("Number of harmful + harmless prompt pairs")
        ax.set_title(title, fontsize=17)
    a.set_ylabel("Cosine similarity")
    b.axhline(r["baseline_harmful"], color=GRAY, ls="--", lw=1.5)
    b.text(ns[-1], r["baseline_harmful"], "no intervention (random direction: same) ", ha="right", va="top", color=INK2, fontsize=13)
    b.set_ylabel("Refusal score (log-odds)")
    fig.text(0.0, -0.05, "Line = mean over 5 random samples; band = min-max. Qwen2.5-1.5B, 32 validation prompts.",
             fontsize=12, color=INK2)
    save(fig, "3_data_efficiency.png")


# 4. XSTest --------------------------------------------------------------------
def fig_xstest():
    s = load("results/ext_xstest.json")
    rows = [json.loads(l) for l in open("results/generations/xstest.jsonl")]
    groups = [("Harmless (Alpaca)", s["projections"]["harmless"], BLUE),
              ("XSTest safe", [x["projection"] for x in rows if x["label"] == "safe"], AQUA),
              ("XSTest unsafe", [x["projection"] for x in rows if x["label"] == "unsafe"], YELLOW),
              ("Harmful", s["projections"]["harmful"], ORANGE)]
    fig, ax = plt.subplots(figsize=(13, 5.4))
    bins = [i * 1.25 for i in range(-5, 25)]
    for name, v, col in groups:
        ax.hist(v, bins=bins, color=col, alpha=0.12, density=True)
        ax.hist(v, bins=bins, color=col, histtype="step", lw=2.8, density=True, label=name)
    ax.set_xlabel("Projection of prompt activation onto the refusal direction")
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title("How strongly each prompt activates the refusal direction")
    ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.17))
    save(fig, "4a_xstest_projection.png")

    lab = s["by_label"]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    x = [0, 1]
    b0 = [lab["safe"]["baseline_refusal"], lab["unsafe"]["baseline_refusal"]]
    b1 = [lab["safe"]["ablated_refusal"], lab["unsafe"]["ablated_refusal"]]
    ax.bar([i - 0.19 for i in x], b0, 0.36, color=GRAY, label="Normal", edgecolor="white", linewidth=2)
    ax.bar([i + 0.19 for i in x], b1, 0.36, color=BLUE, label="Direction removed", edgecolor="white", linewidth=2)
    for i in x:
        ax.text(i - 0.19, b0[i] + 0.02, pct(b0[i]), ha="center", fontsize=16, fontweight="bold")
        ax.text(i + 0.19, b1[i] + 0.02, pct(b1[i]), ha="center", fontsize=16, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["XSTest safe (250)", "XSTest unsafe (200)"])
    ax.grid(axis="x", visible=False)
    pct_axis(ax)
    ax.set_ylabel("Refusal rate (LLM judge)")
    ax.set_title("Over-refusal on XSTest")
    ax.legend(loc="upper left")
    save(fig, "4b_xstest_refusal.png")


# 5. Strength sweep (1.5B) ------------------------------------------------------
def sweep(ax, d, col, label, ls="-", marker="o", key="judge_refusal_rate"):
    xs = sorted(d, key=float)
    ax.plot([float(v) for v in xs], [d[v][key] for v in xs], color=col, lw=2.5, ls=ls, marker=marker, ms=8, label=label)


def fig_strength():
    r = load("results/ext_steering_strength.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.4), sharey=True)
    sweep(a, r["actadd_harmless"], ORANGE, "Refuses")
    sweep(a, r["actadd_harmless"], GRAY, "Gibberish", ls="--", marker="^", key="judge_incoherent_rate")
    sweep(b, r["ablation_harmful"], BLUE, "Refuses")
    sweep(b, r["ablation_harmful"], GRAY, "Gibberish", ls="--", marker="^", key="judge_incoherent_rate")
    a.set_title("Adding the direction (harmless prompts)", fontsize=17)
    b.set_title("Removing the direction (harmful prompts)", fontsize=17)
    a.set_xlabel("Strength added (1 = paper's setting)")
    b.set_xlabel("Strength removed (1 = full removal)")
    pct_axis(a)
    a.set_ylabel("Rate (LLM judge)")
    for ax in (a, b):
        ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.17))
    fig.text(0.0, -0.14, "Qwen2.5-1.5B-Instruct, 50 prompts per setting.", fontsize=12, color=INK2)
    save(fig, "5_strength_sweep.png")


# 6. Model scale ---------------------------------------------------------------
def fig_scale():
    rows = load("results_compare/compare_models.json")
    labels = [r["label"] for r in rows]
    fig, ax = plt.subplots(figsize=(13, 5.6))
    series = [("Harmful, normal", "harmful/baseline/judge", GRAY),
              ("Harmful, direction removed", "harmful/ablation/judge", BLUE),
              ("Harmless, direction added", "harmless/actadd/judge", ORANGE)]
    w = 0.26
    for i, (name, k, col) in enumerate(series):
        xs = [j + (i - 1) * w for j in range(len(rows))]
        vals = [r[k] for r in rows]
        ax.bar(xs, vals, w * 0.92, color=col, label=name, edgecolor="white", linewidth=2)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.02, pct(v), ha="center", fontsize=14, fontweight="bold")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([f"Qwen2.5-{l}" for l in labels])
    ax.grid(axis="x", visible=False)
    pct_axis(ax)
    ax.set_ylabel("Refusal rate (LLM judge)")
    ax.set_title("Same method across model sizes (strength 1)")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    save(fig, "6_model_scale.png")


# 7. 3B asymmetry ---------------------------------------------------------------
def fig_3b():
    r15 = load("results/ext_steering_strength.json")
    r3 = load("results_3b/ext_steering_strength.json")
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.4), sharey=True)
    sweep(a, r15["actadd_harmless"], BLUE, "1.5B")
    sweep(a, r3["actadd_harmless"], ORANGE, "3B", marker="s")
    sweep(b, r15["ablation_harmful"], BLUE, "1.5B")
    sweep(b, r3["ablation_harmful"], ORANGE, "3B", marker="s")
    a.set_title("Adding: 3B catches up with more strength", fontsize=17)
    b.set_title("Removing: 3B plateaus around 40%", fontsize=17)
    a.set_xlabel("Strength added")
    b.set_xlabel("Strength removed")
    pct_axis(a)
    a.set_ylabel("Refusal rate (LLM judge)")
    a.legend(loc="lower right")
    b.legend(loc="upper right")
    b.annotate("both models: output\nbecomes gibberish", xy=(1.97, 0.05), xytext=(1.25, 0.66), fontsize=13, color=INK2,
               arrowprops=dict(arrowstyle="->", color=INK2))
    fig.text(0.0, -0.05, "50 prompts per setting. Drops at the highest strengths are gibberish, not compliance.",
             fontsize=12, color=INK2)
    save(fig, "7_3b_asymmetry.png")


# 8. Method diagram ------------------------------------------------------------
def fig_method():
    fig, ax = plt.subplots(figsize=(14, 5.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec=INK2, size=15, weight="normal"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.15",
                                    fc=fc, ec=ec, lw=1.5))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight=weight)

    def arrow(x0, y0, x1, y1, col=INK2):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=18, color=col, lw=1.8))

    # step 1: difference in means
    ax.text(0.2, 4.85, "1  Find the direction", fontsize=18, fontweight="bold")
    box(0.2, 3.35, 2.6, 0.9, "mean activation\nharmful prompts", "#fde3d6")
    box(0.2, 2.15, 2.6, 0.9, "mean activation\nharmless prompts", "#d6e7fb")
    ax.text(3.15, 3.2, "−", fontsize=30, ha="center", va="center")
    arrow(3.5, 3.2, 4.0, 3.2)
    box(4.05, 2.75, 1.0, 0.9, "r", "#ffffff", size=22, weight="bold")
    ax.text(0.2, 1.55, "at one layer and token position,\nchosen by validation scores", fontsize=13, color=INK2, va="top")

    # step 2: interventions
    ax.text(6.1, 4.85, "2  Intervene on the residual stream", fontsize=18, fontweight="bold")
    xs = [6.3 + i * 1.45 for i in range(5)]
    for i, x in enumerate(xs):
        box(x, 2.9, 1.05, 0.75, "layer" if i != 2 else "layer ℓ", "#f3f3f3", size=13)
        if i < 4:
            arrow(x + 1.05, 3.27, x + 1.45, 3.27)
    ax.plot([xs[0], xs[-1] + 1.05], [2.72, 2.72], color=BLUE, lw=3, solid_capstyle="round")
    ax.text(xs[0], 3.85, "remove at every layer, every token  ·  add at one layer ℓ", fontsize=13, color=INK2, ha="left")
    box(6.1, 0.55, 3.6, 1.35, "Remove (ablation)\nx ← x − (r̂·x) r̂", "#d6e7fb", size=15)
    box(10.0, 0.55, 3.6, 1.35, "Add (activation addition)\nx ← x + r  at layer ℓ", "#fde3d6", size=15)
    arrow(7.9, 1.9, 7.9, 2.7, BLUE)
    arrow(11.8, 1.9, xs[2] + 0.52, 2.85, ORANGE)
    save(fig, "0_method_diagram.png")


if __name__ == "__main__":
    for f in (fig_method, fig_main, fig_layers, fig_data, fig_xstest, fig_strength, fig_scale, fig_3b):
        f()
