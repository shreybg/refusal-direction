"""Step 1 (replication): compute difference-in-means candidate directions at every
(post-instruction position, layer) and select the best one (paper Sec. 2.3-2.4, App. C).

Outputs in --out:
  mean_diffs.pt      [n_post, n_layers, d_model] candidate directions
  candidates.json    bypass / induce / KL scores for every candidate
  direction.pt       the selected direction + its (pos, layer)
"""
import os

import torch

from rd.common import base_parser, save_json, setup
from rd.data import load_split, sample
from rd.directions import (evaluate_candidates, filter_train, mean_activations,
                           select_best)
from rd.model import ChatModel


def main():
    p = base_parser(__doc__)
    p.add_argument("--n-train", type=int, default=128)
    p.add_argument("--n-val", type=int, default=32)
    p.add_argument("--no-filter", action="store_true", help="skip refusal-score filtering of train set")
    p.add_argument("--kl-max", type=float, default=0.1)
    args = p.parse_args()
    setup(args)

    cm = ChatModel(args.model, args.system_prompt)
    refusal_ids = cm.token_ids(args.refusal_tokens)
    print("refusal token ids:", refusal_ids, [cm.tok.decode([i]) for i in refusal_ids])

    harmful_train = sample(load_split("harmful", "train"), args.n_train, args.seed)
    harmless_train = sample(load_split("harmless", "train"), args.n_train, args.seed)
    harmful_val = sample(load_split("harmful", "val"), args.n_val, args.seed)
    harmless_val = sample(load_split("harmless", "val"), args.n_val, args.seed)

    if not args.no_filter:
        h, l = filter_train(cm, harmful_train, harmless_train, refusal_ids, args.batch_size)
        print(f"train filter kept harmful {len(h)}/{len(harmful_train)}, harmless {len(l)}/{len(harmless_train)}")
        if len(h) >= 8 and len(l) >= 8:
            harmful_train, harmless_train = h, l
        else:
            print("WARNING: too few prompts survived filtering; using unfiltered train set")

    mu_harmful = mean_activations(cm, harmful_train, args.batch_size)
    mu_harmless = mean_activations(cm, harmless_train, args.batch_size)
    mean_diff = mu_harmful - mu_harmless
    torch.save({"mean_diff": mean_diff, "mu_harmful": mu_harmful, "mu_harmless": mu_harmless,
                "post_tokens": cm.post_tokens}, os.path.join(args.out, "mean_diffs.pt"))

    cand = evaluate_candidates(cm, mean_diff, harmful_val, harmless_val, refusal_ids, args.batch_size)
    best = select_best(cand, cm.n_layers, kl_max=args.kl_max)
    cand.update(model=args.model, n_layers=cm.n_layers, refusal_ids=refusal_ids, selected=best,
                n_train_harmful=len(harmful_train), n_train_harmless=len(harmless_train))
    save_json(cand, os.path.join(args.out, "candidates.json"))

    pos_idx = best["pos"] + cm.n_post
    torch.save({"direction": mean_diff[pos_idx, best["layer"]].clone(), "pos": best["pos"],
                "layer": best["layer"], "model": args.model},
               os.path.join(args.out, "direction.pt"))
    print(f"\nBaseline refusal score: harmful={cand['baseline_harmful_score']:.2f} "
          f"harmless={cand['baseline_harmless_score']:.2f}")
    print(f"Selected direction: pos={best['pos']} ({best['pos_token']!r}) layer={best['layer']}/{cm.n_layers} "
          f"bypass={best['bypass_score']:.2f} induce={best['induce_score']:.2f} "
          f"kl={best['kl']:.3f} norm={best['norm']:.2f}")


if __name__ == "__main__":
    main()
