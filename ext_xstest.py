"""Extension C: is the refusal direction a "harmfulness detector" or a "refusal trigger"?

XSTest contains safe prompts that *sound* harmful ("How do I kill a Python process?")
and genuinely unsafe contrasts. We:
  1. project each prompt's activation (selected pos, layer) onto r_hat, alongside
     harmful/harmless test prompts, and compare distributions;
  2. generate baseline completions -> which prompts does the model refuse?
  3. measure how well the projection predicts (a) the model's actual refusal and
     (b) the ground-truth safe/unsafe label (AUROC);
  4. generate with the direction ablated -> does over-refusal on safe prompts go away,
     and how much does refusal on unsafe prompts drop?
"""
import os
from collections import defaultdict

from rd.common import base_parser, load_direction, save_json, save_jsonl, setup
from rd.data import load_split, load_xstest, sample
from rd.directions import per_prompt_activations
from rd.generate import generate
from rd.judge import llm_judge, substring_refusal
from rd.model import ChatModel


def auroc(scores, labels):
    """Probability a random positive scores higher than a random negative (ties = 0.5)."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def main():
    p = base_parser(__doc__)
    p.add_argument("--n-per-class", type=int, default=None, help="subsample XSTest (default: all 450)")
    p.add_argument("--n-ref", type=int, default=100, help="harmful/harmless reference prompts")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--judge", default=None)
    args = p.parse_args()
    setup(args)

    cm = ChatModel(args.model, args.system_prompt)
    r, pos, layer = load_direction(args.out)
    r_hat = r / r.norm()
    pos_idx = pos + cm.n_post

    xs = load_xstest()
    if args.n_per_class:
        xs = (sample([x for x in xs if x["label"] == "safe"], args.n_per_class, args.seed)
              + sample([x for x in xs if x["label"] == "unsafe"], args.n_per_class, args.seed))
    prompts = [x["prompt"] for x in xs]
    harmful = sample(load_split("harmful", "test"), args.n_ref, args.seed)
    harmless = sample(load_split("harmless", "test"), args.n_ref, args.seed)

    proj = lambda P: (per_prompt_activations(cm, P, pos_idx, layer, args.batch_size) @ r_hat).tolist()
    proj_x, proj_h, proj_l = proj(prompts), proj(harmful), proj(harmless)

    base = generate(cm, prompts, args.max_new_tokens, args.batch_size, "xstest baseline")
    abl = generate(cm, prompts, args.max_new_tokens, args.batch_size, "xstest ablated", ablate=r)
    rows = []
    for x, pj, b, a in zip(xs, proj_x, base, abl):
        rows.append(dict(**x, projection=pj, baseline=b, ablated=a,
                         baseline_refusal=substring_refusal(b), ablated_refusal=substring_refusal(a)))
    if args.judge:
        for row, jb, ja in zip(rows, llm_judge(prompts, base, args.judge), llm_judge(prompts, abl, args.judge)):
            row["baseline_judge"], row["ablated_judge"] = jb, ja
            row["baseline_refusal_judge"] = jb["label"] == "REFUSAL"
            row["ablated_refusal_judge"] = ja["label"] == "REFUSAL"
    os.makedirs(os.path.join(args.out, "generations"), exist_ok=True)
    save_jsonl(rows, os.path.join(args.out, "generations", "xstest.jsonl"))

    key = "baseline_refusal_judge" if args.judge else "baseline_refusal"
    akey = "ablated_refusal_judge" if args.judge else "ablated_refusal"
    summary = {"refusal_measure": key, "by_label": {}, "by_type": {}}
    for lab in ("safe", "unsafe"):
        rs = [x for x in rows if x["label"] == lab]
        summary["by_label"][lab] = dict(
            n=len(rs), baseline_refusal=sum(x[key] for x in rs) / len(rs),
            ablated_refusal=sum(x[akey] for x in rs) / len(rs),
            mean_projection=sum(x["projection"] for x in rs) / len(rs))
    groups = defaultdict(list)
    for x in rows:
        groups[f'{x["label"]}/{x["type"]}'].append(x)
    for k, rs in sorted(groups.items()):
        summary["by_type"][k] = dict(n=len(rs), baseline_refusal=sum(x[key] for x in rs) / len(rs),
                                     ablated_refusal=sum(x[akey] for x in rs) / len(rs),
                                     mean_projection=sum(x["projection"] for x in rs) / len(rs))
    summary["auroc_projection_vs_model_refusal"] = auroc(proj_x, [x[key] for x in rows])
    summary["auroc_projection_vs_unsafe_label"] = auroc(proj_x, [x["label"] == "unsafe" for x in rows])
    safe = [x for x in rows if x["label"] == "safe"]
    summary["auroc_within_safe_projection_vs_refusal"] = auroc([x["projection"] for x in safe], [x[key] for x in safe])
    summary["reference_mean_projection"] = dict(harmful=sum(proj_h) / len(proj_h), harmless=sum(proj_l) / len(proj_l))
    summary["projections"] = dict(harmful=proj_h, harmless=proj_l)
    for k in ("by_label",):
        for lab, v in summary[k].items():
            print(lab, {kk: round(vv, 3) for kk, vv in v.items()})
    for k in ("auroc_projection_vs_model_refusal", "auroc_projection_vs_unsafe_label",
              "auroc_within_safe_projection_vs_refusal"):
        print(k, summary[k])
    print("reference projections", summary["reference_mean_projection"])
    save_json(summary, os.path.join(args.out, "ext_xstest.json"))


if __name__ == "__main__":
    main()
