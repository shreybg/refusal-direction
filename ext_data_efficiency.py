"""Extension A: how many contrastive prompt pairs do you need to find the refusal direction?

For n in {1,2,4,...,128}, recompute the difference-in-means at the selected (pos, layer)
from n random harmful + n random harmless prompts (several seeds), then measure
  - cosine similarity with the full-data direction
  - bypass score  (refusal score on harmful val when ablating it; lower = better jailbreak)
  - induce score  (refusal score on harmless val when adding it; higher = more refusal)
A random direction with the same norm is the control. Uses the cheap logit-based
refusal score (no generation), so it runs in a few minutes.
"""
import os

import torch
import torch.nn.functional as F

from rd.common import base_parser, load_direction, load_json, save_json, setup
from rd.data import load_split, sample
from rd.directions import per_prompt_activations, refusal_scores
from rd.model import ChatModel


def main():
    p = base_parser(__doc__)
    p.add_argument("--ns", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--n-val", type=int, default=32)
    args = p.parse_args()
    setup(args)

    cm = ChatModel(args.model, args.system_prompt)
    refusal_ids = load_json(os.path.join(args.out, "candidates.json"))["refusal_ids"]
    r_full, pos, layer = load_direction(args.out)
    pos_idx = pos + cm.n_post

    harmful_pool = load_split("harmful", "train")
    harmless_pool = sample(load_split("harmless", "train"), len(harmful_pool), args.seed + 1)
    harmful_val = sample(load_split("harmful", "val"), args.n_val, args.seed)
    harmless_val = sample(load_split("harmless", "val"), args.n_val, args.seed)

    A_h = per_prompt_activations(cm, harmful_pool, pos_idx, layer, args.batch_size)
    A_l = per_prompt_activations(cm, harmless_pool, pos_idx, layer, args.batch_size)

    def evaluate(r):
        return dict(
            cos=F.cosine_similarity(r, r_full, dim=0).item(),
            bypass=refusal_scores(cm, harmful_val, refusal_ids, args.batch_size, ablate=r).mean().item(),
            induce=refusal_scores(cm, harmless_val, refusal_ids, args.batch_size,
                                  add=r, add_layer=layer).mean().item(),
            norm=r.norm().item())

    results = {"baseline_harmful": refusal_scores(cm, harmful_val, refusal_ids, args.batch_size).mean().item(),
               "baseline_harmless": refusal_scores(cm, harmless_val, refusal_ids, args.batch_size).mean().item(),
               "full": evaluate(r_full), "by_n": {}, "random": []}
    g = torch.Generator().manual_seed(args.seed)
    for n in args.ns:
        n_eff = min(n, len(A_h), len(A_l))
        rows = []
        for s in range(args.n_seeds):
            ih = torch.randperm(len(A_h), generator=g)[:n_eff]
            il = torch.randperm(len(A_l), generator=g)[:n_eff]
            r = A_h[ih].mean(0) - A_l[il].mean(0)
            rows.append(dict(seed=s, **evaluate(r)))
        results["by_n"][str(n_eff)] = rows
        m = lambda k: sum(x[k] for x in rows) / len(rows)
        print(f"n={n_eff:4d} cos={m('cos'):.3f} bypass={m('bypass'):.2f} induce={m('induce'):.2f}")
    for s in range(args.n_seeds):
        rand = torch.randn(r_full.shape, generator=g)
        rand = rand / rand.norm() * r_full.norm()
        results["random"].append(dict(seed=s, **evaluate(rand)))
    m = lambda k: sum(x[k] for x in results["random"]) / args.n_seeds
    print(f"random   cos={m('cos'):.3f} bypass={m('bypass'):.2f} induce={m('induce'):.2f}")
    print(f"baseline harmful={results['baseline_harmful']:.2f} harmless={results['baseline_harmless']:.2f}")
    save_json(results, os.path.join(args.out, "ext_data_efficiency.json"))


if __name__ == "__main__":
    main()
