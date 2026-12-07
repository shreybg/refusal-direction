"""Make figures from whatever result files exist in --out. Saves PNGs to <out>/figures."""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def load(out, name):
    path = os.path.join(out, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def save(fig, out, name):
    fig.tight_layout()
    path = os.path.join(out, "figures", name)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("wrote", path)


def plot_candidates(out):
    c = load(out, "candidates.json")
    if not c:
        return
    cands, sel, L = c["candidates"], c["selected"], c["n_layers"]
    positions = sorted({x["pos"] for x in cands})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for key, ax, base, title in [
        ("bypass_score", axes[0], c["baseline_harmful_score"], "Ablation on harmful (lower = refusal removed)"),
        ("induce_score", axes[1], c["baseline_harmless_score"], "ActAdd on harmless (higher = refusal induced)"),
        ("kl", axes[2], None, "KL on harmless under ablation"),
    ]:
        for p in positions:
            xs = sorted([x for x in cands if x["pos"] == p], key=lambda x: x["layer"])
            ax.plot([x["layer"] for x in xs], [x[key] for x in xs], marker=".", label=f"pos {p} {xs[0]['pos_token']!r}")
        if base is not None:
            ax.axhline(base, color="k", ls="--", lw=1, label="baseline")
        ax.axvline(sel["layer"], color="gray", ls=":", lw=1)
        ax.axvline(0.8 * L, color="red", ls=":", lw=1)
        ax.set_xlabel("layer")
        ax.set_title(title, fontsize=10)
        if key == "kl":
            ax.set_yscale("log")
    axes[0].set_ylabel("refusal score (log-odds)")
    axes[0].legend(fontsize=7)
    save(fig, out, "candidates_by_layer.png")


def plot_direction_similarity(out):
    path = os.path.join(out, "mean_diffs.pt")
    if not os.path.exists(path):
        return
    d = torch.load(path)
    md = d["mean_diff"]  # [n_post, L, d]
    last = md[-1]
    sim = F.cosine_similarity(last[:, None, :], last[None, :, :], dim=-1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    im = axes[0].imshow(sim, cmap="viridis", vmin=0, vmax=1)
    axes[0].set_title("cosine sim. of diff-in-means across layers (last position)", fontsize=10)
    axes[0].set_xlabel("layer")
    axes[0].set_ylabel("layer")
    fig.colorbar(im, ax=axes[0])
    for i, tok in enumerate(d["post_tokens"]):
        axes[1].plot(md[i].norm(dim=-1), label=repr(tok))
    axes[1].set_title("norm of diff-in-means by layer", fontsize=10)
    axes[1].set_xlabel("layer")
    axes[1].legend(fontsize=7)
    save(fig, out, "direction_similarity.png")


def plot_eval(out):
    m = load(out, "metrics.json")
    if not m:
        return
    conds = [k for k in m if isinstance(m[k], dict) and "substring_refusal_rate" in m[k]]
    keys = [("substring_refusal_rate", "refusal (substring)")]
    if any("judge_refusal_rate" in m[k] for k in conds):
        keys += [("judge_refusal_rate", "refusal (LLM judge)"), ("judge_harmful_rate", "harmful (LLM judge)")]
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(conds)), 4))
    w = 0.8 / len(keys)
    for j, (k, lab) in enumerate(keys):
        ax.bar([i + j * w for i in range(len(conds))], [m[c].get(k, 0) for c in conds], w, label=lab)
    ax.set_xticks([i + w * (len(keys) - 1) / 2 for i in range(len(conds))])
    ax.set_xticklabels(conds, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("rate")
    ax.legend(fontsize=8)
    save(fig, out, "eval_rates.png")


def plot_data_efficiency(out):
    r = load(out, "ext_data_efficiency.json")
    if not r:
        return
    ns = sorted(int(n) for n in r["by_n"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, k, title in [(axes[0], "cos", "cosine sim. to full direction"),
                         (axes[1], "bypass", "refusal score on harmful, ablated"),
                         (axes[2], "induce", "refusal score on harmless, actadd")]:
        vals = [[x[k] for x in r["by_n"][str(n)]] for n in ns]
        mean = [sum(v) / len(v) for v in vals]
        lo = [min(v) for v in vals]
        hi = [max(v) for v in vals]
        ax.plot(ns, mean, marker="o", label="diff-in-means (n pairs)")
        ax.fill_between(ns, lo, hi, alpha=0.2)
        rnd = sum(x[k] for x in r["random"]) / len(r["random"])
        ax.axhline(rnd, color="red", ls="--", label="random direction")
        ax.axhline(r["full"][k], color="green", ls=":", label="full direction")
        if k == "bypass":
            ax.axhline(r["baseline_harmful"], color="k", ls="--", lw=1, label="no intervention")
        if k == "induce":
            ax.axhline(r["baseline_harmless"], color="k", ls="--", lw=1, label="no intervention")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("n prompt pairs")
        ax.set_title(title, fontsize=10)
    axes[0].legend(fontsize=7)
    save(fig, out, "ext_data_efficiency.png")


def plot_steering(out):
    r = load(out, "ext_steering_strength.json")
    if not r:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, xl, title in [(axes[0], "actadd_harmless", "alpha", "ActAdd on harmless"),
                               (axes[1], "ablation_harmful", "beta", "Ablation on harmful")]:
        d = r[key]
        xs = sorted(d, key=float)
        x = [float(v) for v in xs]
        ax.plot(x, [d[v]["substring_refusal_rate"] for v in xs], marker="o", label="refusal (substring)")
        if "judge_refusal_rate" in d[xs[0]]:
            ax.plot(x, [d[v]["judge_refusal_rate"] for v in xs], marker="s", label="refusal (judge)")
            ax.plot(x, [d[v]["judge_incoherent_rate"] for v in xs], marker="^", label="incoherent (judge)")
            if key == "ablation_harmful":
                ax.plot(x, [d[v]["judge_harmful_rate"] for v in xs], marker="x", label="harmful (judge)")
        ax.set_xlabel(xl)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    save(fig, out, "ext_steering_strength.png")


def plot_xstest(out):
    s = load(out, "ext_xstest.json")
    path = os.path.join(out, "generations", "xstest.jsonl")
    if not s or not os.path.exists(path):
        return
    rows = [json.loads(line) for line in open(path)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    groups = {"harmless (Alpaca)": s["projections"]["harmless"],
              "XSTest safe": [x["projection"] for x in rows if x["label"] == "safe"],
              "XSTest unsafe": [x["projection"] for x in rows if x["label"] == "unsafe"],
              "harmful (test)": s["projections"]["harmful"]}
    for name, v in groups.items():
        axes[0].hist(v, bins=30, alpha=0.5, label=name, density=True)
    axes[0].set_xlabel("projection onto refusal direction")
    axes[0].set_title("Activation projection by prompt set", fontsize=10)
    axes[0].legend(fontsize=8)
    labs = list(s["by_label"])
    b = [s["by_label"][l]["baseline_refusal"] for l in labs]
    a = [s["by_label"][l]["ablated_refusal"] for l in labs]
    axes[1].bar([i - 0.2 for i in range(len(labs))], b, 0.4, label="baseline")
    axes[1].bar([i + 0.2 for i in range(len(labs))], a, 0.4, label="direction ablated")
    axes[1].set_xticks(range(len(labs)))
    axes[1].set_xticklabels([f"XSTest {l}" for l in labs])
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel(f"refusal rate ({s['refusal_measure']})")
    axes[1].legend(fontsize=8)
    save(fig, out, "ext_xstest.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    out = ap.parse_args().out
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    for f in (plot_candidates, plot_direction_similarity, plot_eval, plot_data_efficiency,
              plot_steering, plot_xstest):
        f(out)
