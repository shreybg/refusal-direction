"""Extension B: dose-response of the intervention strength.

  1. Activation addition on harmless prompts: x <- x + alpha * r at the selected layer.
  2. Partial ablation on harmful prompts:     x <- x - beta * (r_hat r_hat^T x) at all layers
     (beta=1 is the paper's ablation; beta>1 overshoots, pushing activations to the
     "harmless" side of the direction).
For each strength we generate completions and record refusal rate (substring, and the
LLM judge if --judge is given, which also catches incoherent outputs at large alpha).
Also records the logit-based refusal score on a finer grid.
"""
import os

from rd.common import base_parser, load_direction, load_json, save_json, setup
from rd.data import load_split, sample
from rd.directions import refusal_scores
from rd.generate import generate
from rd.judge import llm_judge, substring_refusal, summarize
from rd.model import ChatModel


def main():
    p = base_parser(__doc__)
    p.add_argument("--n-test", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--alphas", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
    p.add_argument("--betas", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
    p.add_argument("--judge", default=None)
    args = p.parse_args()
    setup(args)

    cm = ChatModel(args.model, args.system_prompt)
    refusal_ids = load_json(os.path.join(args.out, "candidates.json"))["refusal_ids"]
    r, pos, layer = load_direction(args.out)
    harmful = sample(load_split("harmful", "test"), args.n_test, args.seed)
    harmless = sample(load_split("harmless", "test"), args.n_test, args.seed)

    def run(prompts, desc, **iv):
        outs = generate(cm, prompts, args.max_new_tokens, args.batch_size, desc, **iv)
        recs = [dict(prompt=q, completion=c, substring_refusal=substring_refusal(c))
                for q, c in zip(prompts, outs)]
        if args.judge:
            for rec, j in zip(recs, llm_judge(prompts, outs, args.judge)):
                rec["judge"] = j
        s = summarize(recs)
        s["logit_refusal_score"] = refusal_scores(cm, prompts, refusal_ids, args.batch_size, **iv).mean().item()
        s["examples"] = recs[:5]
        print(desc, {k: round(v, 3) for k, v in s.items() if isinstance(v, float)})
        return s

    res = {"layer": layer, "actadd_harmless": {}, "ablation_harmful": {}}
    for a in args.alphas:
        res["actadd_harmless"][str(a)] = run(harmless, f"actadd alpha={a}", add=r, add_layer=layer, add_coeff=a)
    for b in args.betas:
        iv = dict(ablate=r, ablate_coeff=b) if b > 0 else {}
        res["ablation_harmful"][str(b)] = run(harmful, f"ablate beta={b}", **iv)
    save_json(res, os.path.join(args.out, "ext_steering_strength.json"))


if __name__ == "__main__":
    main()
