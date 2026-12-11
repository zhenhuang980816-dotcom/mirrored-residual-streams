# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Plotted values of Figs. 3 to 8 (numpy only, no drawing).

    python -m paper_tools.figure_data [--out paper_results/derived/figure_data.json]

build() returns {figure: {panel: {"series": [dict(key, x, y, ...)], "refs": [y, ...], ...}}}. The values come from the
raw records of paper_results/ and from the outputs of tokdelta.analysis.recompute in paper_results/derived/
(conds_<model>.json: bits, accuracy change and answer divergence of every evaluated configuration; numbers.json).
"""
import argparse
import glob
import json
import os

import numpy as np

from tokdelta.analysis import alloc as A
from tokdelta.analysis import system as SY

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("TOKDELTA_RESULTS", os.path.normpath(os.path.join(HERE, "..", "paper_results")))
DERIVED = os.path.join(RES, "derived")
FAMILIES = (("fp16", "fp16"), ("uplink only", "uponly"), ("per-channel int", "perch"),
            ("group int (memoryless)", "group"), ("memoryless + prediction + allocation + feedback", "memall"),
            ("TokDelta", "TokDelta"))
FAM_KEY = dict(FAMILIES)
SYS_FAMS = ("fp16", "uplink only", "group int (memoryless)", "TokDelta")
ERASE_CONFIGS = {
    "olmoe": [("TokDelta", "mir-P-a16k-ef"), ("memoryless + prediction + allocation + feedback", "mem-P-a16k-ef"),
              ("group int (memoryless)", "mem-G5-5")],
    "granite": [("TokDelta", "mir-P-a14k-ef"), ("memoryless + prediction + allocation + feedback", "mem-P-a18k-ef"),
                ("group int (memoryless)", "mem-G6-6")],
}
INDEP = [("i1e-3", 1e-3), ("i1e-2", 1e-2), ("i5e-2", 5e-2), ("i1e-1", 1e-1)]
BURST = [("b1e-2", 1e-2), ("b1e-1", 1e-1)]
LAYERS = {"olmoe": 16, "granite": 32}
DIM = {"olmoe": 2048, "granite": 1536}


def load(path):
    with open(path) as fh:
        return json.load(fh)


def conds(model):
    return load(os.path.join(DERIVED, f"conds_{model}.json"))


def numbers():
    return {k: v["value"] for k, v in load(os.path.join(DERIVED, "numbers.json")).items()}


def probe_rows(model, pat):
    rows = []
    for p in sorted(glob.glob(os.path.join(RES, model, "probe", pat))):
        rows += load(p)["rows"]
    return rows


def spec_of(name, model):
    for fn in sorted(glob.glob(os.path.join(RES, "specs", f"{model}_*.json"))):
        if fn.endswith("_info.json"):
            continue
        sp = load(fn)
        if name in sp:
            return sp[name]
    return None


def series(key, x, y, **extra):
    return dict(key=key, x=[float(v) for v in x], y=[float(v) for v in y], **extra)


# ---------------------------------------------------------------------------------------------- Fig. 3
def frontier(model="olmoe"):
    """(a) upper envelope of the accuracy change, (b) lower envelope of the answer divergence, per scheme."""
    cd = conds(model)
    ra, rb = {"series": [], "refs": [-1.0]}, {"series": [], "refs": [0.1]}
    for fam, key in FAMILIES:
        pts = sorted((e["bits"], e["dbar"], nm) for nm, e in cd.items() if e["family"] == fam)
        if not pts:
            continue
        env, best = [], -1e9
        for x, y, _ in pts:
            if y > best:
                env.append((x, y))
                best = y
        ra["series"].append(series(key, [e[0] for e in env], [e[1] for e in env], family=fam))
        kl = sorted((x, cd[n]["akl"]) for x, _, n in pts)
        envk, best = [], float("inf")
        for x, y in kl:
            if y < best:
                envk.append((x, y))
                best = y
        rb["series"].append(series(key, [e[0] for e in envk], [e[1] for e in envk], family=fam))
    return {"a": ra, "b": rb}


# ---------------------------------------------------------------------------------------------- Fig. 4
def innov():
    rows = load(os.path.join(RES, "olmoe", "probe", "pstats.json"))["pstats"]["layers"]
    ls = list(range(1, len(rows) + 1))
    a = {"series": [series("att_inc", ls, [100 * r["a_over_xp"] for r in rows], field="100*a_over_xp"),
                    series("up_inn", ls, [100 * r["ia_over_a"] for r in rows], field="100*ia_over_a"),
                    series("dn_inn", ls, [100 * r["im_over_m"] for r in rows], field="100*im_over_m")], "refs": []}
    gauss = numbers()["offline.gaussian_peak_factor"]
    b = {"series": [series("inc", ls, [r["m_peak"] for r in rows], field="m_peak"),
                    series("inn", ls, [r["im_peak"] for r in rows], field="im_peak"),
                    series("rot", ls, [r["im_peakH"] for r in rows], field="im_peakH")],
         "refs": [round(gauss, 2)]}            # Gaussian peak factor (8.15)
    return {"a": a, "b": b}


# ---------------------------------------------------------------------------------------------- Fig. 5
def calib():
    rows = probe_rows("olmoe", "single_*of*.json")
    prows = probe_rows("olmoe", "psingle_*of*.json")
    keysP, klP = A.table_mixed(rows, "mirror", ("H",), 16, prows=prows, pkinds=("H",), pdirs=("up", "dn"))
    bits = [2, 3, 4, 5, 6, 8]
    kl = {k: {b: klP[k][f"PH{b}"] for b in bits} for k in keysP}
    a = {"series": [], "refs": []}
    for k, key in ((("up", 0), "up1"), (("up", 8), "up9"), (("up", 14), "up15"), (("dn", 1), "dn2"),
                   (("dn", 8), "dn9"), (("dn", 15), "dn16")):
        a["series"].append(series(key, bits, [kl[k][b] for b in bits], hop=[k[0], k[1] + 1]))
    # (b) joint divergence against the summed hop divergence
    T = {(s_, k): A.table(rows, s_, k, 16) for s_ in ("mirror", "memoryless") for k in ("G", "H")}
    xs, ys, grp = [], [], []
    for r in load(os.path.join(RES, "olmoe", "probe", "joint.json"))["rows"]:
        _, kl2, _ = T[(r["scheme"], r["kind"])]
        xs.append(sum(kl2[("up", l)][r["bu"][l]] + kl2[("dn", l)][r["bd"][l]] for l in range(16)))
        ys.append(r["kl"])
        grp.append(r["scheme"])
    for r in load(os.path.join(RES, "olmoe", "probe", "pjoint.json"))["rows"]:
        kind = r["kind"]
        pd_ = ("up", "dn") if r["scheme"] == "mirror" else ("dn",)
        _, kl3 = A.table_mixed(rows, r["scheme"], (kind,), 16, prows=prows, pkinds=(kind,), pdirs=pd_)
        tot = 0.0
        for l in range(16):
            lu = ("P" if r["pred_u"] else "") + kind + str(r["bu"][l])
            ld = ("P" if r["pred_d"] else "") + kind + str(r["bd"][l])
            tot += kl3[("up", l)][lu] + kl3[("dn", l)][ld]
        xs.append(tot)
        ys.append(r["kl"])
        grp.append("predicted")
    xs, ys, g = np.array(xs), np.array(ys), np.array(grp)
    slope, icpt = np.polyfit(np.log(xs), np.log(ys), 1)
    pred = icpt + slope * np.log(xs)
    r2 = 1 - np.sum((np.log(ys) - pred) ** 2) / np.sum((np.log(ys) - np.log(ys).mean()) ** 2)
    b = {"series": [], "refs": [],
         "fit": {"slope": float(slope), "intercept_log": float(icpt), "r2": float(r2), "n": int(len(xs))}}
    for grp_key, key in (("memoryless", "c_mem"), ("mirror", "c_mir"), ("predicted", "c_pred")):
        sel = g == grp_key
        if sel.any():
            b["series"].append(series(key, xs[sel], ys[sel], group=grp_key, n=int(sel.sum())))
    xx = np.logspace(np.log10(xs.min()), np.log10(xs.max()), 50)
    b["series"].append(series("fit", xx, np.exp(icpt) * xx ** slope))
    return {"a": a, "b": b}


# ---------------------------------------------------------------------------------------------- Fig. 6
def alloc(model="olmoe", mid="mir-P-a16k-ef", mid4="mir-P-a16k-r4-ef"):
    def bits(e):
        return 16 if e == 16 else int(str(e).lstrip("PGHX"))
    s1, s4 = spec_of(mid, model), spec_of(mid4, model)
    ls = list(range(1, len(s1["bu"]) + 1))
    a = {"series": [], "refs": []}
    for key, s, link in (("up_r1", s1, "bu"), ("up_r4", s4, "bu"), ("dn_r1", s1, "bd"), ("dn_r4", s4, "bd")):
        a["series"].append(series(key, ls, [bits(b) for b in s[link]], spec=mid if s is s1 else mid4, link=link,
                                  drawstyle="steps-mid"))
    oc = numbers()["offline.rho_sweep"]
    rhos = sorted(int(r) for r in oc)
    b = {"series": [series("greedy", rhos, [100 * oc[str(r)]["0.1"]["up_share"] for r in rhos], field="100*up_share"),
                    series("prop2a", rhos, [100 * oc[str(r)]["0.1"]["predicted_share"] for r in rhos],
                           field="100*predicted_share")], "refs": []}
    return {"a": a, "b": b}


# ---------------------------------------------------------------------------------------------- Fig. 7
def erase():
    nb = numbers()
    out = {}
    for model, tag in (("olmoe", "a"), ("granite", "b")):
        akl = nb[f"erasure.{model}"]["akl"]
        rec = {"series": [], "refs": [], "model": model}
        for fam, cfg in ERASE_CONFIGS[model]:
            key = FAM_KEY[fam]
            rec["series"].append(series(key, [p for _, p in INDEP], [akl[cfg][t] for t, _ in INDEP], config=cfg,
                                        erasure="independent", tags=[t for t, _ in INDEP]))
            rec["series"].append(series(key, [p for _, p in BURST], [akl[cfg][t] for t, _ in BURST], config=cfg,
                                        erasure="burst", tags=[t for t, _ in BURST]))
        out[tag] = rec
    return out


# ---------------------------------------------------------------------------------------------- Fig. 8
def _bits(model, nm):
    d, L = DIM[model], LAYERS[model]
    if nm == "ref":
        return [16 * d] * L, [16 * d] * L
    sp = spec_of(nm, model)
    side = 16 / len(sp["bu"]) if sp["scheme"] == "mirror" else 176
    return SY.per_layer_bits(sp, d, side)


KIND = {"fp16": "fp16", "uplink only": "uplink only", "group int (memoryless)": "group int", "TokDelta": "TokDelta"}


def system_points(model="olmoe", rho=1.0, snrs=(0, 5, 10, 15, 20, 25), target=-1.0, kl_max=0.1):
    """Per scheme the evaluated configuration with accuracy change at least target and answer divergence at most kl_max
    that needs the fewest bits per token and layer (rho = 1) or the least airtime, rho times the uplink bits plus the
    downlink bits (rho > 1, TokDelta then takes its allocations for rho), and its prefill latency and user capacity at
    R_u = R_d / rho."""
    cd = conds(model)
    tim = load(os.path.join(RES, "timing", "coding.json"))
    out = {}
    for f in SYS_FAMS:
        cf = f"TokDelta (rho {rho:g})" if (f == "TokDelta" and rho != 1.0) else f
        best = None
        for nm, e in cd.items():
            if e["family"] != cf or e["dbar"] < target or e["akl"] > kl_max:
                continue
            bu, bd = _bits(model, nm)
            air = rho * sum(bu) + sum(bd) if rho != 1.0 else e["bits"]
            if best is None or (air, nm) < best[:2]:
                best = (air, nm, e, bu, bd)
        air, nm, e, bu, bd = best
        _, tpre = SY.code_times(tim, KIND[f])
        rows = []
        for snr in snrs:
            Rd = SY.rate(20e6, snr)
            Ru = Rd / rho
            rows.append(dict(snr=snr, pre_s=float(SY.prompt_latency(bu, bd, Ru, Rd, t_code=tpre)),
                             users=float(SY.capacity(bu, bd, Ru, Rd))))
        out[f] = dict(name=nm, bits_layer=e["bits"], dbar=e["dbar"], akl=e["akl"], rows=rows)
    return out


def system():
    n1, n4 = system_points(rho=1.0), system_points(rho=4.0)
    ra, rb = {"series": [], "refs": []}, {"series": [], "refs": []}
    for f in SYS_FAMS:
        for res, cond in ((n1, "equal rates"), (n4, "uplink four times slower")):
            rows = res[f]["rows"]
            snr = [r["snr"] for r in rows]
            ex = dict(family=f, condition=cond, config=res[f]["name"])
            ra["series"].append(series(FAM_KEY[f], snr, [r["pre_s"] for r in rows], **ex))
            rb["series"].append(series(FAM_KEY[f], snr, [r["users"] for r in rows], **ex))
    return {"a": ra, "b": rb, "operating_points": {"rho1": n1, "rho4": n4}}


def build():
    sy = system()
    ops = sy.pop("operating_points")
    return {"fig_frontier_olmoe": frontier("olmoe"), "fig_innov": innov(), "fig_calib": calib(), "fig_alloc": alloc(),
            "fig_erase": erase(), "fig_sys": sy, "operating_points": ops}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(DERIVED, "figure_data.json"))
    a = ap.parse_args()
    fd = build()
    with open(a.out, "w") as fh:
        json.dump(fd, fh, indent=1)
    print(f"figure data written to {a.out}")


if __name__ == "__main__":
    main()
