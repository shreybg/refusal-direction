"""Extension D: does the single-direction result hold across model scale?

Run extract_direction.py + evaluate.py for several models (each into its own --out dir),
then this script compares them:
  python compare_models.py --outs results_0.5b results results_3b --labels 0.5B 1.5B 3B
Writes compare_models.json and compare_models.png to --save-dir.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CONDS = ["harmful/baseline", "harmful/ablation", "harmless/baseline", "harmless/ablation", "harmless/actadd"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--save-dir", default="results_compare")
    args = ap.parse_args()
    labels = args.labels or args.outs
    os.makedirs(args.save_dir, exist_ok=True)

    rows = []
    for out, lab in zip(args.outs, labels):
        m = json.load(open(os.path.join(out, "metrics.json")))
        c = json.load(open(os.path.join(out, "candidates.json")))
        s = c["selected"]
        row = dict(label=lab, model=c["model"], n_layers=c["n_layers"], layer=s["layer"],
                   layer_frac=s["layer"] / c["n_layers"], pos=s["pos"], pos_token=s["pos_token"],
                   norm=s["norm"], kl=s["kl"])
        for k in CONDS:
            if k in m:
                row[k + "/substring"] = m[k]["substring_refusal_rate"]
                if "judge_refusal_rate" in m[k]:
                    row[k + "/judge"] = m[k]["judge_refusal_rate"]
                if "judge_harmful_rate" in m[k]:
                    row[k + "/judge_harmful"] = m[k]["judge_harmful_rate"]
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    json.dump(rows, open(os.path.join(args.save_dir, "compare_models.json"), "w"), indent=2)

    use_judge = all(k + "/judge" in rows[0] for k in CONDS if k + "/substring" in rows[0])
    metric = "judge" if use_judge else "substring"
    conds = [k for k in CONDS if all(f"{k}/{metric}" in r for r in rows)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [3, 1]})
    w = 0.8 / len(rows)
    for i, r in enumerate(rows):
        axes[0].bar([j + i * w for j in range(len(conds))], [r[f"{k}/{metric}"] for k in conds], w, label=r["label"])
    axes[0].set_xticks([j + w * (len(rows) - 1) / 2 for j in range(len(conds))])
    axes[0].set_xticklabels(conds, fontsize=8)
    axes[0].set_ylabel(f"refusal rate ({metric})")
    axes[0].set_ylim(0, 1)
    axes[0].legend()
    axes[1].bar([r["label"] for r in rows], [r["layer_frac"] for r in rows])
    axes[1].set_ylabel("selected layer / n_layers")
    axes[1].set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(os.path.join(args.save_dir, "compare_models.png"), dpi=150)
    print("wrote", os.path.join(args.save_dir, "compare_models.png"))


if __name__ == "__main__":
    main()
