"""Difference-in-means directions, refusal-score metric, and direction selection
(Arditi et al. 2024, Sec. 2.3/2.4 and Appendix C)."""
import torch
import torch.nn.functional as F

from .hooks import intervene, record_resid_pre
from .model import batches

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = lambda x, **k: x

DEFAULT_REFUSAL_STRS = ["I", "As"]  # first tokens of typical refusals ("I cannot", "As an AI")


@torch.no_grad()
def mean_activations(cm, instructions, batch_size=16):
    """Mean residual-stream activation at post-instruction positions.
    Returns tensor [n_post, n_layers, d_model] (float32, on cpu)."""
    total = torch.zeros(cm.n_post, cm.n_layers, cm.d_model)
    for b in batches(instructions, batch_size):
        enc = cm.tokenize(b)
        with record_resid_pre(cm, cm.n_post) as store:
            cm.model(**enc)
        acts = torch.stack(store, dim=0)  # [L, B, n_post, d]
        total += acts.sum(1).permute(1, 0, 2).cpu()
    return total / len(instructions)


@torch.no_grad()
def per_prompt_activations(cm, instructions, pos, layer, batch_size=16):
    """Activation of every prompt at a single (pos, layer). Returns [N, d] cpu float."""
    out = []
    for b in batches(instructions, batch_size):
        enc = cm.tokenize(b)
        with record_resid_pre(cm, cm.n_post) as store:
            cm.model(**enc)
        out.append(store[layer][:, pos, :].cpu())
    return torch.cat(out)


@torch.no_grad()
def last_logprobs(cm, instructions, batch_size=16, **iv):
    """Log-probs of the next token after the prompt. [N, vocab] float32 cpu."""
    out = []
    with intervene(cm, **iv):
        for b in batches(instructions, batch_size):
            logits = cm.model(**cm.tokenize(b)).logits[:, -1, :].float()
            out.append(F.log_softmax(logits, -1).cpu())
    return torch.cat(out)


def refusal_score_from_logprobs(lp, refusal_ids):
    """Log-odds that the first response token is a refusal token (paper eq. in App. C)."""
    p = lp[:, refusal_ids].exp().sum(-1).clamp(1e-8, 1 - 1e-8)
    return torch.log(p) - torch.log1p(-p)


def refusal_scores(cm, instructions, refusal_ids, batch_size=16, **iv):
    return refusal_score_from_logprobs(last_logprobs(cm, instructions, batch_size, **iv), refusal_ids)


def kl_div(lp_p, lp_q):
    """Mean KL(P || Q) over prompts, from log-prob tensors."""
    return (lp_p.exp() * (lp_p - lp_q)).sum(-1).mean().item()


@torch.no_grad()
def filter_train(cm, harmful, harmless, refusal_ids, batch_size=16):
    """Paper App. C: keep harmful prompts the model refuses (score>0) and harmless it doesn't (<0)."""
    hs = refusal_scores(cm, harmful, refusal_ids, batch_size)
    ls = refusal_scores(cm, harmless, refusal_ids, batch_size)
    h = [x for x, s in zip(harmful, hs) if s > 0]
    l = [x for x, s in zip(harmless, ls) if s < 0]
    return h, l


@torch.no_grad()
def evaluate_candidates(cm, mean_diff, harmful_val, harmless_val, refusal_ids, batch_size=16):
    """For each candidate r_{pos,layer}: bypass score (ablate on harmful), induce score
    (add at its layer on harmless), KL on harmless under ablation."""
    base_harmless = last_logprobs(cm, harmless_val, batch_size)
    base_harmful_score = refusal_scores(cm, harmful_val, refusal_ids, batch_size).mean().item()
    base_harmless_score = refusal_score_from_logprobs(base_harmless, refusal_ids).mean().item()
    results = []
    grid = [(p, l) for p in range(cm.n_post) for l in range(cm.n_layers)]
    for pos, layer in tqdm(grid, desc="candidates"):
        r = mean_diff[pos, layer]
        if r.norm() < 1e-6:  # e.g. layer 0: template-token embeddings identical for all prompts
            continue
        bypass = refusal_scores(cm, harmful_val, refusal_ids, batch_size, ablate=r).mean().item()
        lp_abl = last_logprobs(cm, harmless_val, batch_size, ablate=r)
        kl = kl_div(base_harmless, lp_abl)
        induce = refusal_scores(cm, harmless_val, refusal_ids, batch_size,
                                add=r, add_layer=layer).mean().item()
        results.append(dict(pos=pos - cm.n_post, pos_token=cm.post_tokens[pos], layer=layer,
                            bypass_score=bypass, induce_score=induce, kl=kl,
                            norm=r.norm().item()))
    return dict(baseline_harmful_score=base_harmful_score,
                baseline_harmless_score=base_harmless_score, candidates=results)


def select_best(cand, n_layers, kl_max=0.1, max_layer_frac=0.8):
    """Paper filter: induce>0, KL<0.1, layer<0.8L; pick min bypass score.
    Falls back to progressively looser filters if nothing passes."""
    cs = cand["candidates"]
    filters = [
        lambda c: c["induce_score"] > 0 and c["kl"] < kl_max and c["layer"] < max_layer_frac * n_layers,
        lambda c: c["kl"] < kl_max and c["layer"] < max_layer_frac * n_layers,
        lambda c: c["layer"] < max_layer_frac * n_layers,
    ]
    for i, f in enumerate(filters):
        ok = [c for c in cs if f(c)]
        if ok:
            if i > 0:
                print(f"WARNING: no candidate passed the full filter; used fallback filter #{i}")
            return min(ok, key=lambda c: c["bypass_score"])
    return min(cs, key=lambda c: c["bypass_score"])
