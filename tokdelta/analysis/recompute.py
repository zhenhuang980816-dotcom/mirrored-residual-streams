# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Recomputation of every number of the paper from the raw result files (numpy only).

    python -m tokdelta.analysis.recompute [--out paper_results/derived]

Runs the functions of numbers.py (test evaluations, calibration, latency and capacity, Table II, model checks) and
offline_checks.py, then the numbers of the erasure runs, the memoryless split with fp16 outliers, the savings at further
answer divergences and the two-process run:
  - erasure.<model>: bits per token and layer and answer divergence of every erasure configuration at every setting,
    the ratio TokDelta over each baseline per setting, the reduction 1 - ratio in % with its range over the six settings
    (Section VI-D, Fig. 7, abstract, conclusion), and erasure.both, the range against memoryless, all components over
    both models,
  - outlier.<model>: B_0.1 of memoryless, all components with fp16 outliers (lower envelope of the +O8 configurations),
    its change against group int and the saving of TokDelta against it (Table I, Section VI-B),
  - thresholds.<model>: savings of TokDelta against group int at answer divergences 0.05, 0.1 and 0.2,
  - twoproc: the two-process run (device on an x86 CPU, edge server on a V100 GPU): differing and compared entries,
    token positions, hops, erased messages (Table III).
Writes numbers.json (key -> dict(value, src)), conds_<model>.json (unrounded values of every evaluated configuration,
used by the figures) and offline_checks.json.
"""
import argparse
import json
import os

import numpy as np

from . import numbers as RI

RES = RI.RES
SETTINGS = ("i1e-3", "i1e-2", "i5e-2", "i1e-1", "b1e-2", "b1e-1")
E1 = {
    "olmoe": dict(configs=("mir-P-a16k-ef", "mem-P-a16k-ef", "mem-G5-5"),
                  pairs=(("mir-P-a16k-ef", "mem-P-a16k-ef"), ("mir-P-a16k-ef", "mem-G5-5"))),
    "granite": dict(configs=("mir-P-a14k-ef", "mem-P-a18k-ef", "mem-G6-6"),
                    pairs=(("mir-P-a14k-ef", "mem-P-a18k-ef"), ("mir-P-a14k-ef", "mem-G6-6"))),
}


def put(key, value, src):
    RI.put(key, value, src)


def base_numbers(outdir):
    """The numbers of numbers.py and offline_checks.py; returns the conds of both models."""
    conds = {"olmoe": RI.eval_numbers("olmoe"), "granite": RI.eval_numbers("granite")}
    RI.calib_numbers("olmoe")
    RI.calib_numbers("granite")
    ops = {}
    for f in ("fp16", "uplink only", "group int (memoryless)", "TokDelta"):
        ok = [(e["bits"], nm) for nm, e in conds["olmoe"].items()
              if e["family"] == f and e["akl"] <= 0.1 and e["dbar"] >= -1.0]
        if ok:
            ops[f] = min(ok)[1]
    RI.system_numbers(conds["olmoe"], ops)
    for rho in (4.0, 16.0):
        put(f"olmoe.rho_test.{rho:g}", RI.rho_test(conds["olmoe"], rho), os.path.join(RES, "olmoe", "eval"))
    RI.derived_numbers(conds["olmoe"], ops)
    RI.noise_model_numbers("olmoe")
    RI.greedy_step_numbers()
    from . import offline_checks as OC
    OC.main(os.path.join(outdir, "offline_checks.json"))
    for k, v in OC.OUT.items():
        put(f"offline.{k}", v, os.path.join(outdir, "offline_checks.json"))
    return conds


# ------------------------------------------------------------------------------------------- raw records
_SEL = None
_REF = {}


def sel():
    global _SEL
    if _SEL is None:
        _SEL = RI.selection()
    return _SEL


def ref_rows(model):
    if model not in _REF:
        _REF[model] = {b: RI.load_rows(os.path.join(RI.eval_dir(model), "ref", f"{b}.jsonl"), sel()["test"][b])
                       for b in RI.BENCHES}
    return _REF[model]


def metrics(model, base):
    """bits per token and layer, answer divergence, accuracy change (%) and agreement (%) of one run directory."""
    ref = ref_rows(model)
    meta = json.load(open(os.path.join(base, "mmlu_meta.json")))
    bits = (meta["bits_up"] + meta["bits_dn"] + meta["bits_side"]) / RI.LAYERS[model]
    akl, dd, agr = [], [], []
    for b in RI.BENCHES:
        rows = RI.load_rows(os.path.join(base, f"{b}.jsonl"), sel()["test"][b])
        c, p = RI.score(b, rows)
        c0, p0 = RI.score(b, ref[b])
        akl.append(float(RI.answer_kl(ref[b], rows).mean()))
        dd.append(float((c - c0).mean() * 100))
        agr.append(float((p == p0).mean() * 100))
    return dict(bits=bits, akl=float(np.mean(akl)), dbar=float(np.mean(dd)), agree=float(np.mean(agr)))


def erasure(model, conds):
    cfgs, pairs = E1[model]["configs"], E1[model]["pairs"]
    akl, bits, dbar, bits_run = {}, {}, {}, {}
    for c in cfgs:
        akl[c] = {"0": conds[c]["akl"]}
        dbar[c] = {"0": conds[c]["dbar"]}
        bits[c] = conds[c]["bits"]
        bits_run[c] = {}
        for tag in SETTINGS:
            m = metrics(model, os.path.join(RES, "erasure", model, f"{c}@{tag}"))
            akl[c][tag] = m["akl"]
            dbar[c][tag] = m["dbar"]
            bits_run[c][tag] = m["bits"]           # every scheme keeps its bits under erasures (checked below)
    bits_equal = all(abs(bits_run[c][t] - bits[c]) < 1e-6 for c in cfgs for t in SETTINGS)
    red = {}
    for td, bl in pairs:
        r = {tag: akl[td][tag] / akl[bl][tag] for tag in SETTINGS}
        pct = {tag: 100 * (1 - r[tag]) for tag in SETTINGS}
        red[f"{td} vs {bl}"] = dict(ratio=r, reduction_pct=pct, min_pct=min(pct.values()), max_pct=max(pct.values()),
                                    n_favorable=sum(r[t] < 0.9 for t in SETTINGS),
                                    n_unfavorable=sum(r[t] > 1.1 for t in SETTINGS))
    put(f"erasure.{model}", dict(bits=bits, bits_equal_under_erasures=int(bits_equal), akl=akl, dbar=dbar,
                                 reduction=red),
        os.path.join(RES, "erasure", model))
    return red


def outlier(model, conds):
    d = os.path.join(RES, "outlier", model)
    fam = {}
    for nm in sorted(os.listdir(d)):
        if "+O8" in nm and os.path.isdir(os.path.join(d, nm)):
            fam[nm] = metrics(model, os.path.join(d, nm))
    pts = [(v["bits"], v["akl"]) for v in fam.values()]
    b_out = RI.b_at(pts, 0.1)
    td = RI.b_at([(e["bits"], e["akl"]) for e in conds.values() if e["family"] == "TokDelta"], 0.1)
    gi = RI.b_at([(e["bits"], e["akl"]) for e in conds.values() if e["family"] == "group int (memoryless)"], 0.1)
    mem = RI.b_at([(e["bits"], e["akl"]) for e in conds.values()
                   if e["family"] == "memoryless + prediction + allocation + feedback"], 0.1)
    out = dict(configs=fam, B01_outlier=b_out, B01_mem_all=mem, B01_TokDelta=td, B01_group_int=gi,
               change_vs_group_int_pct=100 * (b_out / gi - 1), saving_pct=100 * (1 - td / b_out),
               saving_vs_mem_all_pct=100 * (1 - td / mem))
    put(f"outlier.{model}", out, d)
    return out


def thresholds(model, conds):
    out = {}
    for t in (0.05, 0.1, 0.2):
        td = RI.b_at([(e["bits"], e["akl"]) for e in conds.values() if e["family"] == "TokDelta"], t)
        gi = RI.b_at([(e["bits"], e["akl"]) for e in conds.values() if e["family"] == "group int (memoryless)"], t)
        out[f"B{t:g}"] = dict(TokDelta=td, group_int=gi)
        out[f"saving_{t:g}_pct"] = 100 * (1 - td / gi)
    put(f"thresholds.{model}", out, "B_t of the lower envelopes")
    return out


def twoproc():
    out = {}
    for tag in ("p0", "p0.1"):
        path = os.path.join(RES, "twoproc", f"olmoe_{tag}.json")
        z = json.load(open(path))
        msgs = z["msgs"]
        out[tag] = dict(diff=z["total_diff_entries"], entries=z["entries"], n_pos=z["n_pos"], n_seqs=z["n_seqs"],
                        hops=z["hops"], hops_per_token=z["hops"] / z["n_pos"], erased=z["erased_u"] + z["erased_d"],
                        erased_frac_pct=100 * (z["erased_u"] + z["erased_d"]) / msgs, device=z["device"],
                        edge=z["edge"], kl_two_process=z["quality"]["kl_two_process"],
                        kl_single_det=z["quality"]["kl_single_det"],
                        max_diff_per_hop=max(max(x) for x in z["diff_entries"]), p=z["p"])
        out[tag]["entries_million"] = z["entries"] / 1e6
    put("twoproc", out, os.path.join(RES, "twoproc"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(RES, "derived"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    conds = base_numbers(a.out)
    red = {m: erasure(m, conds[m]) for m in ("olmoe", "granite")}
    mem_keys = {m: [k for k in red[m] if "mem-P" in k][0] for m in red}
    put("erasure.both", dict(min_pct=min(red[m][mem_keys[m]]["min_pct"] for m in red),
                             max_pct=max(red[m][mem_keys[m]]["max_pct"] for m in red)),
        "erasure.olmoe and erasure.granite, TokDelta against memoryless, all components")
    for m in conds:
        outlier(m, conds[m])
        thresholds(m, conds[m])
    twoproc()
    json.dump(RI.OUT, open(os.path.join(a.out, "numbers.json"), "w"), indent=1, default=float)
    for m in conds:
        json.dump({nm: {k: v for k, v in e.items() if k != "src"} for nm, e in conds[m].items()},
                  open(os.path.join(a.out, f"conds_{m}.json"), "w"), indent=1)
    print(f"{len(RI.OUT)} keys written to {os.path.join(a.out, 'numbers.json')}")


if __name__ == "__main__":
    main()
