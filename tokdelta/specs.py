# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Hop configurations of the test evaluation (spec files for evaluate.py).

    python -m tokdelta.specs olmoe   --probe RUNS/olmoe/probe   --out OUT
    python -m tokdelta.specs granite --probe RUNS/granite/probe --out OUT

Names: ref (fp16); mem-<mode><bu>-<bd> and mir-<mode><bu>-<bd>, uniform bit widths on the uplink and the downlink of the
memoryless and the mirrored split (bd = 16: fp16 downlink); allocations <split>-<modes>-a<budget>k[-r<rho>][-ef] from
the hop table of the probes: modes G, GH (group int with or without rotation per hop), H, or P (G, H, PG, PH per hop),
budget in thousands of bits per token and layer, rho the airtime ratio of the uplink to the downlink (tau_up = rho),
ef the error-feedback weights chosen on the calibration configurations. The memoryless split predicts only its downlink.
Files: <model>_uniform.json, <model>_alloc.json (OLMoE) or <model>_halloc.json (Granite), <model>_palloc.json,
<model>_palloc2.json and <model>_palloc16.json (OLMoE), <model>_pefalloc.json, each allocation file with _info.json
(summed hop divergence, bits per layer, airtime units).
"""
import argparse
import glob
import json
import math
import os

from .analysis import alloc as A

LAYERS = {"olmoe": 16, "granite": 32}
MEM_PAIRS = [(8, 16), (4, 16), (8, 8), (6, 6), (4, 8), (5, 5), (4, 6), (4, 5), (4, 4), (3, 8)]
MIR_PAIRS = [(4, 16), (3, 16), (2, 16), (6, 6), (4, 8), (5, 5), (3, 8), (4, 6), (4, 5), (4, 4), (3, 6), (3, 5),
             (3, 4), (2, 8)]
EXTRA = {   # further uniform configurations: (split, mode, bu, bd)
    "olmoe": [("mem", "G", 3, 3), ("mem", "G", 3, 4), ("mem", "G", 3, 5), ("mem", "G", 4, 3), ("mem", "G", 5, 4),
              ("mem", "H", 3, 3), ("mem", "H", 3, 4), ("mem", "H", 3, 5), ("mem", "H", 4, 3), ("mem", "H", 4, 4),
              ("mem", "H", 4, 5), ("mem", "H", 5, 4), ("mem", "H", 5, 5),
              ("mir", "H", 2, 4), ("mir", "H", 2, 5), ("mir", "H", 3, 3), ("mir", "H", 3, 4), ("mir", "H", 3, 5),
              ("mir", "H", 4, 4), ("mir", "H", 4, 5), ("mir", "H", 5, 5)],
    "granite": [("mem", "H", 4, 4), ("mem", "H", 4, 5), ("mem", "H", 5, 5), ("mem", "H", 5, 6), ("mem", "H", 6, 6),
                ("mir", "G", 5, 6), ("mir", "H", 3, 5), ("mir", "H", 4, 4), ("mir", "H", 4, 5), ("mir", "H", 5, 5),
                ("mir", "H", 5, 6)],
}
SPLIT = {"mem": "memoryless", "mir": "mirror"}


def conv(v):
    return 16 if v == "X16" else v


def bits_of(a):
    return sum(A.msg_bits(b) for b in a.values())


def uniform(model):
    L = LAYERS[model]
    s = {"ref": dict(scheme="mirror", kind="G", bu=[16] * L, bd=[16] * L)}
    for bu, bd in MEM_PAIRS:
        s[f"mem-G{bu}-{bd}"] = dict(scheme="memoryless", kind="G", bu=[bu] * L, bd=[bd] * L)
    for bu, bd in MIR_PAIRS:
        s[f"mir-G{bu}-{bd}"] = dict(scheme="mirror", kind="G", bu=[bu] * L, bd=[bd] * L)
    for sp, kind, bu, bd in EXTRA[model]:
        s[f"{sp}-{kind}{bu}-{bd}"] = dict(scheme=SPLIT[sp], kind=kind, bu=[bu] * L, bd=[bd] * L)
    return s


def rows_of(probe, pat):
    return A.load_single(sorted(glob.glob(os.path.join(probe, pat))))


def tag_of(scheme):
    return "mir" if scheme == "mirror" else "mem"


def alloc_specs(model, probe):
    """Allocations without prediction over G and H per hop (GH) or G only."""
    L = LAYERS[model]
    rows = rows_of(probe, "single_*of*.json")
    sp, info = {}, {}

    def add(scheme, kinds, tgt, rho=1.0):
        keys, kl = A.table_mixed(rows, scheme, kinds, L)
        tau = {k: (rho if k[0] == "up" else 1.0) for k in keys}
        b, ksum, a = A.pick_bits(A.greedy_frontier(keys, kl, tau), tgt * L, bits_of)
        nm = f"{tag_of(scheme)}-{''.join(kinds)}-a{tgt // 1000}k" + (f"-r{rho:g}" if rho != 1 else "")
        sp[nm] = dict(scheme=scheme, kind=kinds[0], bu=[conv(a[("up", l)]) for l in range(L)],
                      bd=[conv(a[("dn", l)]) for l in range(L)])
        info[nm] = dict(sum_kl=ksum, bits_layer=b / L, airtime_units=sum(tau[k] * A.msg_bits(a[k]) for k in keys) / L)

    for tgt in (12000, 14000, 16000, 18000, 20000):
        add("mirror", ("G", "H"), tgt)
    for tgt in (14000, 16000, 18000, 20000):
        add("memoryless", ("G", "H"), tgt)
    for tgt in (14000, 16000, 18000):
        add("mirror", ("G",), tgt)
    for tgt in (16000, 18000):
        add("memoryless", ("G",), tgt)
    for tgt in (14000, 16000, 18000):
        add("mirror", ("G", "H"), tgt, rho=4.0)
    return sp, info


def halloc_specs(model, probe, mir_targets=(16000, 18000, 20000, 22000, 24000),
                 mem_targets=(18000, 20000, 22000, 24000, 26000)):
    """Allocations without prediction over the rotated quantizer only (models probed with mode H only)."""
    L = LAYERS[model]
    rows = rows_of(probe, "single_*of*.json")
    sp, info = {}, {}
    for scheme, tgts in (("mirror", mir_targets), ("memoryless", mem_targets)):
        keys, kl = A.table_mixed(rows, scheme, ("H",), L)
        fr = A.greedy_frontier(keys, kl, {k: 1.0 for k in keys})
        for tgt in tgts:
            b, ksum, a = A.pick_bits(fr, tgt * L, bits_of)
            nm = f"{tag_of(scheme)}-H-a{tgt // 1000}k"
            sp[nm] = dict(scheme=scheme, kind="H", bu=[conv(a[("up", l)]) for l in range(L)],
                          bd=[conv(a[("dn", l)]) for l in range(L)])
            info[nm] = dict(sum_kl=ksum, bits_layer=b / L)
    return sp, info


def palloc_specs(model, probe, mem_targets):
    """Allocations with prediction: the mirrored split chooses per hop among G, H, PG, PH; the memoryless split among
    G, H on the uplink and G, H, PG, PH on the downlink (its downlink predictor reads the received expert input)."""
    L = LAYERS[model]
    rows = rows_of(probe, "single_*of*.json")
    prows = rows_of(probe, "psingle_*of*.json")
    sp, info = {}, {}

    def add(scheme, tgt, rho=1.0):
        pdirs = ("up", "dn") if scheme == "mirror" else ("dn",)
        keys, kl = A.table_mixed(rows, scheme, ("G", "H"), L, prows=prows, pkinds=("G", "H"), pdirs=pdirs)
        tau = {k: (rho if k[0] == "up" else 1.0) for k in keys}
        b, ksum, a = A.pick_bits(A.greedy_frontier(keys, kl, tau), tgt * L, bits_of)
        nm = f"{tag_of(scheme)}-P-a{tgt // 1000}k" + (f"-r{rho:g}" if rho != 1 else "")
        sp[nm] = dict(scheme=scheme, kind="H", bu=[conv(a[("up", l)]) for l in range(L)],
                      bd=[conv(a[("dn", l)]) for l in range(L)])
        info[nm] = dict(sum_kl=ksum, bits_layer=b / L, airtime_units=sum(tau[k] * A.msg_bits(a[k]) for k in keys) / L)

    for tgt in (8000, 10000, 12000, 14000, 16000, 18000):
        add("mirror", tgt)
    for tgt in mem_targets:
        add("memoryless", tgt)
    for tgt in (10000, 12000, 14000):
        add("mirror", tgt, rho=4.0)
    return sp, info


def feedback_weights(probe, scheme):
    """Error-feedback weights with the smallest mean log divergence over the uniform calibration configurations."""
    agg = {}
    for r in json.load(open(os.path.join(probe, "pefjoint.json")))["rows"]:
        if r["scheme"] == scheme:
            agg.setdefault((r["ef_u"], r["ef_d"]), []).append(math.log(max(r["kl"], 1e-12)))
    best = min(agg, key=lambda k: sum(agg[k]) / len(agg[k]))
    return best, {f"{k}": sum(v) / len(v) for k, v in agg.items()}


def pefalloc_specs(probe, base):
    """The allocations with prediction of palloc with error feedback (mirrored: both links; memoryless: downlink)."""
    (eu, ed), score_m = feedback_weights(probe, "mirror")
    (_, edm), score_x = feedback_weights(probe, "memoryless")
    sp = {}
    for nm, e in base.items():
        e2 = dict(e)
        if e["scheme"] == "mirror":
            e2["ef_u"], e2["ef_d"] = eu, ed
        else:
            e2["ef_d"] = edm
        sp[nm + "-ef"] = e2
    info = dict(mirror_weights=[eu, ed], memoryless_weight=edm, scores_mirror=score_m, scores_memoryless=score_x)
    return sp, info


def palloc2_specs(model, probe, targets, rho):
    """Airtime-aware allocations with prediction and feedback (tau_up = rho) and, for rho = 4, the allocation for equal
    rates at the largest budget; names mir-P-a<k>k-r<rho>-ef and mir-P-a<k>k-ef."""
    L = LAYERS[model]
    rows = rows_of(probe, "single_*of*.json")
    prows = rows_of(probe, "psingle_*of*.json")
    (eu, ed), _ = feedback_weights(probe, "mirror")
    keys, kl = A.table_mixed(rows, "mirror", ("G", "H"), L, prows=prows, pkinds=("G", "H"), pdirs=("up", "dn"))
    sp, info = {}, {}
    runs = ((rho, targets), (1.0, (targets[-1],))) if rho == 4.0 else ((rho, targets),)
    for r_, tgts in runs:
        tau = {k: (r_ if k[0] == "up" else 1.0) for k in keys}
        fr = A.greedy_frontier(keys, kl, tau)
        for tgt in tgts:
            b, ksum, a = A.pick_bits(fr, tgt * L, bits_of)
            nm = f"mir-P-a{tgt // 1000}k" + (f"-r{r_:g}" if r_ != 1 else "") + "-ef"
            sp[nm] = dict(scheme="mirror", kind="H", bu=[conv(a[("up", l)]) for l in range(L)],
                          bd=[conv(a[("dn", l)]) for l in range(L)], ef_u=eu, ef_d=ed)
            info[nm] = dict(sum_kl=ksum, bits_layer=b / L,
                            airtime_units=sum(tau[k] * A.msg_bits(a[k]) for k in keys) / L)
    return sp, info


def build(model, probe):
    """{file stem: (specs, info or None)}."""
    out = {"uniform": (uniform(model), None)}
    if model == "olmoe":
        out["alloc"] = alloc_specs(model, probe)
        out["palloc"] = palloc_specs(model, probe, (12000, 14000, 16000, 18000))
        out["palloc2"] = palloc2_specs(model, probe, (16000, 18000, 20000), 4.0)
        out["palloc16"] = palloc2_specs(model, probe, (14000, 16000, 18000, 20000, 22000), 16.0)
    else:
        out["halloc"] = halloc_specs(model, probe)
        out["palloc"] = palloc_specs(model, probe, (12000, 14000, 16000, 18000, 20000, 22000))
    out["pefalloc"] = pefalloc_specs(probe, out["palloc"][0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=tuple(LAYERS))
    ap.add_argument("--probe", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for stem, (sp, info) in build(a.model, a.probe).items():
        path = os.path.join(a.out, f"{a.model}_{stem}.json")
        json.dump(sp, open(path, "w"), indent=1)
        if info is not None:
            json.dump(info, open(path.replace(".json", "_info.json"), "w"), indent=1)
        print(path, len(sp), "configurations")


if __name__ == "__main__":
    main()
