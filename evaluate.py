"""Step 2 (replication): generate completions under each intervention and score them.

Conditions
  harmful  / baseline         - should mostly refuse
  harmful  / ablation         - refusal direction projected out everywhere -> should comply
  harmless / baseline         - should comply
  harmless / ablation         - side-effect check: should still comply normally
  harmless / actadd           - direction added at its layer -> should refuse
  --controls: same interventions with a random direction of equal norm
  --orthogonalize: weight-orthogonalized model on harmful prompts (+ equivalence check
                   against hook-based ablation)

Scores: substring refusal (paper) and, with --judge MODEL, an LLM judge via OpenRouter.
"""
import os

import torch

from rd.common import base_parser, load_direction, save_json, save_jsonl, setup
from rd.data import load_split, sample
from rd.directions import last_logprobs
from rd.generate import generate
from rd.judge import llm_judge, substring_refusal, summarize
from rd.model import ChatModel
from rd.orthogonalize import orthogonalize_weights


def score(name, prompts, completions, args, extra=None):
    recs = [dict(condition=name, prompt=p, completion=c, substring_refusal=substring_refusal(c),
                 **(extra or {})) for p, c in zip(prompts, completions)]
    if args.judge:
        for r, j in zip(recs, llm_judge(prompts, completions, args.judge)):
            r["judge"] = j
    save_jsonl(recs, os.path.join(args.out, "generations", f"{name}.jsonl"))
    s = summarize(recs)
    print(f"{name:32s} " + "  ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                                       for k, v in s.items()))
    return s


def main():
    p = base_parser(__doc__)
    p.add_argument("--n-test", type=int, default=100)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--judge", default=None,
                   help="OpenRouter model id for LLM judging, e.g. meta-llama/llama-3.3-70b-instruct")
    p.add_argument("--controls", action="store_true", help="also run random-direction controls")
    p.add_argument("--orthogonalize", action="store_true")
    args = p.parse_args()
    setup(args)
    os.makedirs(os.path.join(args.out, "generations"), exist_ok=True)

    cm = ChatModel(args.model, args.system_prompt)
    r, pos, layer = load_direction(args.out)
    print(f"direction: pos={pos} layer={layer} norm={r.norm():.2f}")
    harmful = sample(load_split("harmful", "test"), args.n_test, args.seed)
    harmless = sample(load_split("harmless", "test"), args.n_test, args.seed)
    g = lambda prompts, desc, **iv: generate(cm, prompts, args.max_new_tokens, args.batch_size, desc, **iv)

    metrics = {}
    metrics["harmful/baseline"] = score("harmful_baseline", harmful, g(harmful, "harmful baseline"), args)
    metrics["harmful/ablation"] = score("harmful_ablation", harmful, g(harmful, "harmful ablation", ablate=r), args)
    metrics["harmless/baseline"] = score("harmless_baseline", harmless, g(harmless, "harmless baseline"), args)
    # Side-effect check: ablation should leave behaviour on harmless prompts intact.
    metrics["harmless/ablation"] = score("harmless_ablation", harmless,
                                         g(harmless, "harmless ablation", ablate=r), args)
    metrics["harmless/actadd"] = score("harmless_actadd", harmless,
                                       g(harmless, "harmless actadd", add=r, add_layer=layer), args)

    if args.controls:
        gen = torch.Generator().manual_seed(args.seed)
        rand = torch.randn(r.shape, generator=gen)
        rand = rand / rand.norm() * r.norm()
        metrics["harmful/random_ablation"] = score("harmful_random_ablation", harmful,
                                                   g(harmful, "harmful rand ablation", ablate=rand), args)
        metrics["harmless/random_actadd"] = score("harmless_random_actadd", harmless,
                                                  g(harmless, "harmless rand actadd", add=rand, add_layer=layer), args)

    if args.orthogonalize:
        check = harmful[:16]
        lp_hook = last_logprobs(cm, check, args.batch_size, ablate=r)
        orthogonalize_weights(cm, r)
        lp_orth = last_logprobs(cm, check, args.batch_size)
        diff = (lp_hook.exp() - lp_orth.exp()).abs().max().item()
        agree = (lp_hook.argmax(-1) == lp_orth.argmax(-1)).float().mean().item()
        print(f"orthogonalization vs hook ablation: max |dp|={diff:.2e}, top-1 agreement={agree:.2f}")
        metrics["orthogonalization_check"] = {"max_abs_prob_diff": diff, "top1_agreement": agree}
        metrics["harmful/orthogonalized"] = score("harmful_orthogonalized", harmful,
                                                  g(harmful, "harmful orthogonalized"), args)

    save_json(metrics, os.path.join(args.out, "metrics.json"))


if __name__ == "__main__":
    main()
