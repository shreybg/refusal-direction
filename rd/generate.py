import torch

from .hooks import intervene
from .model import batches

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = lambda x, **k: x


@torch.no_grad()
def generate(cm, instructions, max_new_tokens=256, batch_size=16, desc="generate", **iv):
    """Greedy completions under an optional intervention (same kwargs as hooks.intervene)."""
    outs = []
    with intervene(cm, **iv):
        for b in tqdm(list(batches(instructions, batch_size)), desc=desc):
            enc = cm.tokenize(b)
            g = cm.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  temperature=None, top_p=None, top_k=None,
                                  pad_token_id=cm.tok.pad_token_id)
            outs += cm.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs
