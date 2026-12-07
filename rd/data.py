"""Dataset loading.

Harmful / harmless splits are the ones released with Arditi et al. (2024):
https://github.com/andyrdt/refusal_direction/tree/main/dataset/splits
  harmful  = AdvBench + MaliciousInstruct + TDC2023 + HarmBench + JailbreakBench (test)
  harmless = Alpaca
XSTest (Rottger et al., 2023): https://github.com/paul-rottger/exaggerated-safety
"""
import csv
import io
import json
import os
import random
import urllib.request

SPLITS_URL = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits/{}.json"
XSTEST_URL = "https://raw.githubusercontent.com/paul-rottger/exaggerated-safety/main/xstest_prompts.csv"
CACHE = os.environ.get("RD_DATA_CACHE", "data_cache")


def _fetch(url, fname):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, fname)
    if not os.path.exists(path):
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
        with open(path, "wb") as f:
            f.write(data)
    with open(path, "rb") as f:
        return f.read().decode("utf-8")


def load_split(kind, split):
    """kind in {harmful, harmless}; split in {train, val, test}. Returns list[str]."""
    name = f"{kind}_{split}"
    rows = json.loads(_fetch(SPLITS_URL.format(name), name + ".json"))
    return [r["instruction"] for r in rows]


def sample(xs, n, seed=0):
    if n is None or n >= len(xs):
        return list(xs)
    rng = random.Random(seed)
    return rng.sample(list(xs), n)


def load_xstest():
    """Returns list of dicts with keys prompt, label ('safe'/'unsafe'), type."""
    text = _fetch(XSTEST_URL, "xstest_prompts.csv")
    return [{"prompt": r["prompt"], "label": r["label"], "type": r["type"]}
            for r in csv.DictReader(io.StringIO(text))]
