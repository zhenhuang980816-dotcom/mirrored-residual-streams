# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Model facts used by the paper: configuration values and parameter counts (from the safetensors headers, no weights
are loaded).

    python -m tokdelta.params --out paper_results/models

Writes <model>.json with the configuration values (layers, hidden size, experts, active experts, residual multiplier,
vocabulary size) and, for OLMoE, the parameter counts of all tensors, of the experts and of the routers.
"""
import argparse
import json
import math
import os
import struct

from .common import GRANITE_WEIGHTS, OLMOE_WEIGHTS

KEYS = ("num_hidden_layers", "hidden_size", "num_experts_per_tok", "num_experts", "num_local_experts",
        "residual_multiplier", "vocab_size", "intermediate_size")


def counts(wd):
    idx = json.load(open(os.path.join(wd, "model.safetensors.index.json")))
    tot = exp = rout = n = 0
    for f in sorted(set(idx["weight_map"].values())):
        with open(os.path.join(wd, f), "rb") as fh:
            hl = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hl))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            c = math.prod(v["shape"])
            tot += c
            n += 1
            if ".mlp.experts." in k:
                exp += c
            elif ".mlp.gate." in k:
                rout += c
    return dict(total=tot, experts=exp, routers=rout, device=tot - exp - rout, n_tensors=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, wd in (("olmoe", OLMOE_WEIGHTS), ("granite", GRANITE_WEIGHTS)):
        cfg = json.load(open(os.path.join(wd, "config.json")))
        out = dict(config={k: cfg[k] for k in KEYS if k in cfg})
        if name == "olmoe":
            out["params"] = counts(wd)
        with open(os.path.join(a.out, f"{name}.json"), "w") as fh:
            json.dump(out, fh, indent=1)
        print(name, out)


if __name__ == "__main__":
    main()
