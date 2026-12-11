# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Hop configurations of the erasure runs and of the memoryless split with fp16 outliers (spec files for evaluate.py).

    python -m tokdelta.specs_erasure --specs SPECS --out OUT

Erasures: the compared configurations with independent erasures of single messages (probability 1e-3, 1e-2, 5e-2,
1e-1) and burst erasures of all messages of a sequence at one hop (1e-2, 1e-1), seed 1111; names <config>@<setting>.
fp16 outliers: the memoryless allocations with prediction and feedback whose uplink entries also send the 8 entries of
largest magnitude in fp16 with their indices, with (+O8H) or without (+O8G) the rotation.
Files: erasure_<model>.json and outlier_<model>.json.
"""
import argparse
import json
import os

SETTINGS = {"i1e-3": dict(mode="indep", p=1e-3), "i1e-2": dict(mode="indep", p=1e-2),
            "i5e-2": dict(mode="indep", p=5e-2), "i1e-1": dict(mode="indep", p=1e-1),
            "b1e-2": dict(mode="burst", p=1e-2), "b1e-1": dict(mode="burst", p=1e-1)}
SEED = 1111
ERASURE = {"olmoe": ("mir-P-a16k-ef", "mem-P-a16k-ef", "mem-G5-5"),
           "granite": ("mir-P-a14k-ef", "mem-P-a18k-ef", "mem-G6-6")}
OUTLIER = {"olmoe": [("mem-P-a14k-ef", True), ("mem-P-a16k-ef", True), ("mem-P-a18k-ef", True),
                     ("mem-P-a16k-ef", False), ("mem-P-a18k-ef", False)],
           "granite": [("mem-P-a14k-ef", True), ("mem-P-a16k-ef", True), ("mem-P-a18k-ef", True)]}


def loader(specs_dir, model):
    def load(name):
        for f in (f"{model}_pefalloc.json", f"{model}_uniform.json"):
            d = json.load(open(os.path.join(specs_dir, f)))
            if name in d:
                return dict(d[name])
        raise KeyError(name)
    return load


def outlier_entry(b, rot, k=8):
    """'H4' -> 'OH4k8' (rot) or 'OG4k8' (not rot); 'G4' -> 'OG4k8'; an integer b -> 'OG<b>k8'."""
    if isinstance(b, int):
        return f"OG{b}k{k}"
    assert not b.startswith("P"), b
    kind = b[0] if rot else "G"
    return f"O{kind}{b[1:]}k{k}"


def build(specs_dir, model):
    load = loader(specs_dir, model)
    er = {}
    for c in ERASURE[model]:
        for tag, e in SETTINGS.items():
            s = load(c)
            s["erase"] = dict(e, seed=SEED)
            er[f"{c}@{tag}"] = s
    out = {}
    for c, rot in OUTLIER[model]:
        s = load(c)
        out[f"{c}+O8{'H' if rot else 'G'}"] = dict(s, bu=[outlier_entry(x, rot) for x in s["bu"]])
    return er, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for model in ("olmoe", "granite"):
        er, out = build(a.specs, model)
        for stem, d in (("erasure", er), ("outlier", out)):
            path = os.path.join(a.out, f"{stem}_{model}.json")
            json.dump(d, open(path, "w"), indent=1)
            print(path, len(d), "configurations")


if __name__ == "__main__":
    main()
