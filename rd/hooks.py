"""Interventions on the residual stream via forward hooks.

- Directional ablation (paper eq. 4): x <- x - r_hat r_hat^T x, applied at every
  layer and every token: block inputs, attention outputs, MLP outputs, block outputs.
- Activation addition (paper eq. 3): x <- x + coeff * r at the input of one layer,
  at every token position.
"""
from contextlib import contextmanager

import torch


def _project_out(x, d):
    d = d.to(device=x.device, dtype=x.dtype)
    return x - (x @ d).unsqueeze(-1) * d


def _map_hidden(args, kwargs, fn):
    if args:
        return (fn(args[0]),) + tuple(args[1:]), kwargs
    kwargs = dict(kwargs)
    kwargs["hidden_states"] = fn(kwargs["hidden_states"])
    return args, kwargs


def _map_output(out, fn):
    if isinstance(out, tuple):
        return (fn(out[0]),) + tuple(out[1:])
    return fn(out)


@contextmanager
def intervene(cm, ablate=None, add=None, add_layer=None, add_coeff=1.0, ablate_coeff=1.0):
    """Context manager. `ablate`: direction to project out (any norm).
    `add`: vector to add at layer `add_layer` (used un-normalised, scaled by add_coeff).
    `ablate_coeff` < 1 gives partial ablation (x <- x - c * proj)."""
    handles = []
    try:
        if ablate is not None:
            d = (ablate / ablate.norm()).float()

            def fn(x):
                if ablate_coeff == 1.0:
                    return _project_out(x, d)
                dd = d.to(device=x.device, dtype=x.dtype)
                return x - ablate_coeff * (x @ dd).unsqueeze(-1) * dd

            pre = lambda m, a, k: _map_hidden(a, k, fn)
            post = lambda m, i, o: _map_output(o, fn)
            for layer in cm.layers:
                handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
                handles.append(layer.register_forward_hook(post))
                for sub in ("self_attn", "mlp"):
                    if hasattr(layer, sub):
                        handles.append(getattr(layer, sub).register_forward_hook(post))
        if add is not None:
            v = (add_coeff * add).float()

            def addfn(x):
                return x + v.to(device=x.device, dtype=x.dtype)

            handles.append(cm.layers[add_layer].register_forward_pre_hook(
                lambda m, a, k: _map_hidden(a, k, addfn), with_kwargs=True))
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def record_resid_pre(cm, n_last):
    """Records the residual stream at the input of each layer, last `n_last` positions.
    Yields a list (one entry per layer) that gets filled with tensors [B, n_last, d]."""
    store = [None] * cm.n_layers
    handles = []

    def make(i):
        def hook(m, a, k):
            x = a[0] if a else k["hidden_states"]
            store[i] = x[:, -n_last:, :].detach().float()
        return hook

    try:
        for i, layer in enumerate(cm.layers):
            handles.append(layer.register_forward_pre_hook(make(i), with_kwargs=True))
        yield store
    finally:
        for h in handles:
            h.remove()
