import argparse
import json
import os
import random

import torch


def base_parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--out", default="results")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--system-prompt", default=None)
    p.add_argument("--refusal-tokens", nargs="+", default=["I", "As"],
                   help="strings whose first token counts as a refusal token")
    return p


def setup(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_jsonl(rows, path):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load_direction(out):
    d = torch.load(os.path.join(out, "direction.pt"))
    return d["direction"], d["pos"], d["layer"]
