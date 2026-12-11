# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Numbers of the paper recomputed from the raw result files (numpy only).

Reads the raw records of paper_results/ (environment variable TOKDELTA_RESULTS) and implements
  - the scoring (MMLU: arg max of the four letter log-probabilities; ARC-Challenge and HellaSwag: arg max of the
    completion log-probability divided by its length in characters), the accuracy change against the uncompressed
    model, its equal-weight mean over the three benchmarks and the agreement with the uncompressed answer,
  - the answer divergence (KL divergence of the softmax over the option log-probabilities, uncompressed || coded),
  - the bits per token and layer of every configuration from its metadata,
  - B_t, the bits at which the lower envelope of the answer divergence of a scheme reaches t, interpolated linearly in
    log bits and log divergence between evaluated configurations (Tables I and II),
  - the calibration numbers (single-hop divergence spread, decay rates, the log-log fit of the joint divergence against
    the summed hop divergences, energies and peak factors of the increments and innovations; Table IV, Figs. 4 and 5),
  - the latency and capacity model of Section II with the V100 timings (Fig. 8),
  - the comparison of the allocations for rho = 4 and rho = 16 with those for equal rates on the test benchmarks
    (Table II), the error-energy model (19) against the probes, and the gap bound of the greedy allocation.
Every value is stored with the file it comes from (put). recompute.py runs these functions and writes numbers.json.
"""
import glob
import json
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("TOKDELTA_RESULTS", os.path.normpath(os.path.join(HERE, "..", "..", "paper_results")))
SPECS = os.path.join(RES, "specs")
BENCHES = ("mmlu", "arc", "hellaswag")
LAYERS = {"olmoe": 16, "granite": 32}
DIM = {"olmoe": 2048, "granite": 1536}
OUT = {}


def put(key, value, src):
    rel = lambda s: os.path.relpath(s, os.path.dirname(RES)) if isinstance(s, str) and os.path.isabs(s) else s  # noqa: E731
    src = [rel(s) for s in src] if isinstance(src, (list, tuple)) else rel(src)
    OUT[key] = dict(value=value, src=src)


# ------------------------------------------------------------------------------------------- test evaluations
def occ(ids):
    seen, out = {}, []
    for i in ids:
        out.append((i, seen.get(i, 0)))
        seen[i] = seen.get(i, 0) + 1
    return out


def load_rows(path, order):
    recs = [json.loads(x) for x in open(path) if x.strip()]
    m = dict(zip(occ([r["id"] for r in recs]), recs))
    assert len(m) == len(recs) == len(order), path
    return [m[k] for k in occ(order)]


def score(bench, rows):
    if bench == "mmlu":
        pred = np.array([int(np.argmax(r["lp"])) for r in rows])
        gold = np.array([r["answer"] for r in rows])
    else:
        pred = np.array([int(np.argmax(np.asarray(r["lp"], float) / np.asarray(r["nchar"], float))) for r in rows])
        gold = np.array([r["gold"] for r in rows])
    return (pred == gold).astype(float), pred


def answer_kl(ref, rows):
    out = []
    for a, b in zip(ref, rows):
        la = np.asarray(a["lp"], float)
        lb = np.asarray(b["lp"], float)
        la = la - la.max() - np.log(np.exp(la - la.max()).sum())
        lb = lb - lb.max() - np.log(np.exp(lb - lb.max()).sum())
        out.append(float(np.sum(np.exp(la) * (la - lb))))
    return np.array(out)


def family(name):
    """Scheme of a configuration name (same naming as the experiments; re-implemented)."""
    if name == "ref":
        return "fp16"
    if name.startswith("base:"):
        return "per-channel int" if "-u" in name else "PCA + PQ"
    sch, rest = name.split("-", 1)
    ef = rest.endswith("-ef")
    _m = re.search(r"-r(\d+)", rest)
    rtag = f" (rho {_m.group(1)})" if _m else ""
    if sch == "mir":
        if rest.startswith("P-a"):
            return ("TokDelta" if ef else "TokDelta without feedback") + rtag
        if rest.startswith("PH"):
            return "mirror + prediction" + (" + feedback" if ef else "") + ", uniform"
        if rest.startswith(("GH-a", "G-a", "H-a")):
            return "mirror + allocation" + rtag
        if rest.startswith("H"):
            return "mirror + rotation, uniform"
        return "mirror, uplink only" if rest.endswith("-16") else "mirror, group int"
    if rest.startswith("P-a"):
        return "memoryless + prediction + allocation" + (" + feedback" if ef else "")
    if rest.startswith("PH"):
        return "memoryless + prediction" + (" + feedback" if ef else "") + ", uniform"
    if rest.startswith(("GH-a", "G-a", "H-a")):
        return "memoryless + allocation"
    if rest.startswith("H"):
        return "memoryless + rotation, uniform"
    return "uplink only" if rest.endswith("-16") else "group int (memoryless)"


def eval_dir(model):
    return os.path.join(RES, model, "eval")


def selection():
    return json.load(open(os.path.join(RES, "data", "selection.json")))


def evaluate(model):
    sel = selection()
    edir = eval_dir(model)
    L, d = LAYERS[model], DIM[model]
    ref = {b: load_rows(os.path.join(edir, "ref", f"{b}.jsonl"), sel["test"][b]) for b in BENCHES}
    rc = {b: score(b, ref[b]) for b in BENCHES}
    conds = {}
    names = sorted(os.listdir(edir))
    if model == "olmoe":
        pdir = os.path.join(RES, "baselines", "eval")
        names += ["base:" + n for n in sorted(os.listdir(pdir)) if n.startswith("M-") and n.endswith("-Dq")]
    for nm in names:
        base = os.path.join(RES, "baselines", "eval", nm[5:]) if nm.startswith("base:") else os.path.join(edir, nm)
        if not all(os.path.exists(os.path.join(base, f"{b}.jsonl")) for b in BENCHES):
            continue
        meta = json.load(open(os.path.join(base, "mmlu_meta.json")))
        if nm == "ref":
            bits = 2 * 16 * d
        elif nm.startswith("base:"):
            up, dn = meta["s1_up_down_bits"]
            bits = up + dn + 176
        else:
            bits = (meta["bits_up"] + meta["bits_dn"] + meta["bits_side"]) / L
        e = dict(bits=bits, family=family(nm))
        dsum, akl, agr = 0.0, [], []
        for b in BENCHES:
            rows = load_rows(os.path.join(base, f"{b}.jsonl"), sel["test"][b])
            c, p = score(b, rows)
            dd = (c - rc[b][0]) * 100
            e[b] = float(c.mean() * 100)
            dsum += dd.mean()
            akl.append(float(answer_kl(ref[b], rows).mean()))
            agr.append(float((p == rc[b][1]).mean() * 100))
        e["dbar"] = float(dsum / 3)
        e["akl"] = float(np.mean(akl))
        e["agree"] = float(np.mean(agr))
        e["src"] = os.path.relpath(base, os.path.dirname(RES))
        conds[nm] = e
    return conds, {b: float(rc[b][0].mean() * 100) for b in BENCHES}


def b_at(points, t):
    """points (bits, akl); lower envelope; first crossing of t; log-log interpolation."""
    env, best = [], float("inf")
    for x, y in sorted(points):
        best = min(best, y)
        env.append((x, best))
    for i, (x, y) in enumerate(env):
        if y <= t:
            if i == 0:
                return x
            x0, y0 = env[i - 1]
            if y == y0:
                return x
            w = (math.log(t) - math.log(y0)) / (math.log(y) - math.log(y0))
            return math.exp(math.log(x0) + w * (math.log(x) - math.log(x0)))
    return float("inf")


def eval_numbers(model):
    conds, refacc = evaluate(model)
    for b, v in refacc.items():
        put(f"{model}.ref.{b}", v, os.path.join(eval_dir(model), "ref", f"{b}.jsonl"))
    fams = {}
    for nm, e in conds.items():
        fams.setdefault(e["family"], []).append((e["bits"], e["akl"], nm))
        put(f"{model}.cond.{nm}", dict(bits=e["bits"], dbar=round(e["dbar"], 3),
                                       akl=round(e["akl"], 4), agree=round(e["agree"], 2),
                                       acc=[round(e[b], 2) for b in BENCHES]), e["src"])
    for f, pts in fams.items():
        for t in (0.05, 0.1):
            put(f"{model}.B{t}.{f}", b_at([(x, y) for x, y, _ in pts], t), sorted(n for _, _, n in pts))
        ok = [(x, n) for x, y, n in pts if y <= 0.1]
        if ok:
            put(f"{model}.op.{f}", min(ok)[1], "cheapest configuration with answer divergence at most 0.1")
    return conds


# ------------------------------------------------------------------------------------------- calibration probes
def probe_dir(model):
    return os.path.join(RES, model, "probe")


def hop_table(model, kind, pred):
    """KL[(scheme, dir, layer)][bits] of single-hop probes; pred=True uses the predicted probes (psingle)."""
    pdir = probe_dir(model)
    pat = "psingle_*of*.json" if pred else "single_*of*.json"
    tab = {}
    for p in sorted(glob.glob(os.path.join(pdir, pat))):
        for r in json.load(open(p))["rows"]:
            if r["kind"] != kind:
                continue
            if pred and not ((r["dir"] == "up" and r.get("pred_u")) or (r["dir"] == "dn" and r.get("pred_d"))):
                continue
            tab.setdefault((r["scheme"], r["dir"], r["layer"]), {})[r["bits"]] = r["kl"]
    return tab


def hop_kl(tab_np, tab_p, scheme, dr, layer, bits, pred):
    if bits is None or bits >= 16:
        return 0.0
    tab = tab_p if pred else tab_np
    key = (scheme, dr, layer)
    if dr == "dn" and key not in tab:              # memoryless downlink probes = mirror downlink probes
        key = ("mirror", dr, layer)
    return tab[key][bits]


def calib_numbers(model):
    L = LAYERS[model]
    pdir = probe_dir(model)
    kinds = sorted({r["kind"] for p in glob.glob(os.path.join(pdir, "single_*of*.json")) for r in json.load(open(p))["rows"]})
    tabs = {(k, pr): hop_table(model, k, pr) for k in kinds for pr in (False, True)}
    for k in kinds:
        for pr in (False, True):
            t = tabs[(k, pr)]
            keys = [("mirror", dr, l) for dr in ("up", "dn") for l in range(L) if ("mirror", dr, l) in t]
            if len(keys) != 2 * L:
                continue
            tag = ("P" if pr else "") + k
            v4 = np.array([t[x][4] for x in keys])
            put(f"{model}.hop4.{tag}", dict(min=float(v4.min()), max=float(v4.max()), ratio=float(v4.max() / v4.min()),
                                          am_gm=float(v4.mean() / math.exp(np.log(v4).mean())),
                                          argmin=list(keys[int(v4.argmin())]), argmax=list(keys[int(v4.argmax())])),
                pdir)
            beta = []
            for x in keys:
                bb = np.array([3, 4, 5, 6], float)
                yy = np.log2([t[x][int(b)] for b in bb])
                beta.append(-np.polyfit(bb, yy, 1)[0])
            put(f"{model}.beta.{tag}", dict(min=float(min(beta)), max=float(max(beta)), median=float(np.median(beta))), pdir)
    xs, ys, grp = [], [], []
    jp = os.path.join(pdir, "joint.json")
    if os.path.exists(jp):
        for r in json.load(open(jp))["rows"]:
            if r["kind"] not in kinds:
                continue
            s = sum(hop_kl(tabs[(r["kind"], False)], None, r["scheme"], "up", l, r["bu"][l], False)
                    + hop_kl(tabs[(r["kind"], False)], None, r["scheme"], "dn", l, r["bd"][l], False) for l in range(L))
            xs.append(s)
            ys.append(r["kl"])
            grp.append(r["scheme"])
    pjp = os.path.join(pdir, "pjoint.json")
    if os.path.exists(pjp):
        for r in json.load(open(pjp))["rows"]:
            tn, tp = tabs[(r["kind"], False)], tabs[(r["kind"], True)]
            s = 0.0
            for l in range(L):
                s += hop_kl(tn, tp, r["scheme"], "up", l, r["bu"][l], r["pred_u"])
                s += hop_kl(tn, tp, r["scheme"], "dn", l, r["bd"][l], r["pred_d"])
            xs.append(s)
            ys.append(r["kl"])
            grp.append("pred")
    if xs:
        lx, ly = np.log(xs), np.log(ys)
        sl, ic = np.polyfit(lx, ly, 1)
        r2 = 1 - np.sum((ly - (ic + sl * lx)) ** 2) / np.sum((ly - ly.mean()) ** 2)
        # slope alpha, intercept and c0 = exp(intercept) of the fit ln D = alpha ln sum_k D_k + ln c0 (Section V-A)
        put(f"{model}.klfit", dict(n=len(xs), n_pred=grp.count("pred"), slope=float(sl), r2=float(r2),
                                   intercept=float(ic), c0=float(math.exp(ic))), [jp, pjp])
    for nm in ("joint.json", "ef.json", "pefjoint.json"):
        p = os.path.join(pdir, nm)
        if os.path.exists(p):
            put(f"{model}.{nm[:-5]}", {f"{r['scheme']}:{r['kind']}:{r['name']}": round(r["kl"], 4)
                                        for r in json.load(open(p))["rows"]}, p)
    p = os.path.join(pdir, "pstats.json")
    if os.path.exists(p):
        z = json.load(open(p))["pstats"]
        rows = z["layers"]
        g = lambda k, ls: [rows[l][k] for l in ls]  # noqa: E731
        put(f"{model}.pstats", dict(
            a_over_xp_l4_15=[100 * min(g("a_over_xp", range(3, 15))), 100 * max(g("a_over_xp", range(3, 15)))],
            a_over_xp_all_max=100 * max(g("a_over_xp", range(L))),
            ia_over_a=[100 * min(g("ia_over_a", range(L))), 100 * max(g("ia_over_a", range(L)))],
            im_over_m=[100 * min(g("im_over_m", range(L))), 100 * max(g("im_over_m", range(L)))],
            ia_over_a_l1_l16=[100 * rows[0]["ia_over_a"], 100 * rows[L - 1]["ia_over_a"]],
            im_over_m_l2_4=[100 * min(g("im_over_m", (1, 2, 3))), 100 * max(g("im_over_m", (1, 2, 3)))],
            m_peak=[min(g("m_peak", range(L))), max(g("m_peak", range(L)))],
            m_peak_l2_5_9_11=[min(g("m_peak", (1, 2, 3, 4, 8, 9, 10))), max(g("m_peak", (1, 2, 3, 4, 8, 9, 10)))],
            im_peak_max=max(g("im_peak", range(L))), im_peakH_max=max(g("im_peakH", range(L)))), p)
        fx = z.get("fixed_vs_float")
        if fx is not None:
            put(f"{model}.fixed_vs_float", fx, p)


# ------------------------------------------------------------------------------------------- latency and capacity
T_ATT, T_ROUTER, T_EXP1, N_ACT = 205.9e-6, 32.1e-6, 26.4e-6, 8           # V100 timings (CUDA graph), timing/layers.json
P_ATT, P_ROUTER, P_EXP = 621.9e-6, 83.7e-6, 64 * 46.4e-6


def system_numbers(conds, ops, snr_db=10.0, W=20e6, ta=0.5e-3, n=512, nu=10.0):
    tp = os.path.join(RES, "timing", "coding.json")
    tim = json.load(open(tp)) if os.path.exists(tp) else None
    R = W * math.log2(1 + 10 ** (snr_db / 10))
    put("sys.rate_mbps", R / 1e6, "R = W log2(1 + SNR)")
    for fam, nm in ops.items():
        e = conds[nm]
        L = 16
        bits_tok = e["bits"] * L
        if tim is None:
            continue
        g = lambda k: tim[k]["graph"] * 1e-6  # noqa: E731
        if fam == "fp16":
            cd, cp = 0.0, 0.0
        elif fam == "uplink only":
            cd, cp = g("quant_G4_n1"), g("quant_G4_n512")
        elif fam == "TokDelta":
            cd = 2 * g("quant_H4_n1") + g("pred_up_n1") + g("pred_dn_n1")
            cp = 2 * g("quant_H4_n512") + g("pred_up_n512") + g("pred_dn_n512")
        else:
            cd, cp = 2 * g("quant_G4_n1"), 2 * g("quant_G4_n512")
        dec = L * (T_ATT + cd + T_ROUTER + N_ACT * T_EXP1 + cd + 2 * ta) + bits_tok / R
        pre = L * (P_ATT + cp + P_ROUTER + P_EXP + cp + 2 * ta) + n * bits_tok / R
        users = R / (nu * bits_tok)
        put(f"sys.{fam}", dict(config=nm, bits_layer=e["bits"], decode_ms=dec * 1e3, prefill_s=pre, users=users,
                               code_dec_us=cd * 1e6, code_pre_us=cp * 1e6), tp)
    # derived ratios quoted in the paper (computed from the unrounded values above)
    v = {f: OUT[f"sys.{f}"]["value"] for f in ops if f"sys.{f}" in OUT}
    if "TokDelta" in v and "fp16" in v and "group int (memoryless)" in v:
        put("sys.derived", dict(
            prefill_saving_vs_fp16=1 - v["TokDelta"]["prefill_s"] / v["fp16"]["prefill_s"],
            prefill_saving_vs_group_int=1 - v["TokDelta"]["prefill_s"] / v["group int (memoryless)"]["prefill_s"],
            users_ratio_vs_fp16=v["TokDelta"]["users"] / v["fp16"]["users"]), tp)


def rho_test(conds, rho=4.0, model="olmoe"):
    """Test-set comparison of the allocations for rho and for equal rates (with feedback): airtime per layer at rho
    (uplink bits times rho plus downlink bits, from the spec files) at answer KL 0.05, 0.1 and 0.2, and the ratio of the
    test answer KL to the summed hop divergence of the calibration table for the allocations at 16k to 20k."""
    specs, info = {}, {}
    for fn in sorted(glob.glob(os.path.join(SPECS, f"{model}_*.json"))):
        (info if fn.endswith("_info.json") else specs).update(json.load(open(fn)))
    d = DIM[model]
    L = LAYERS[model]

    def width(e):
        return 16 if e == 16 else int(str(e).lstrip("PGHX"))

    def mbits(e):
        b = width(e)
        return 16 * d if b >= 16 else d * b + 16 * d // 128

    tag = f"-r{rho:g}"
    fam = {"rho1": [], "rho": []}
    ratios = []
    for nm, e in conds.items():
        if not (nm.startswith("mir-P-a") and nm.endswith("-ef")):
            continue
        key = "rho" if tag + "-" in nm else ("rho1" if "-r" not in nm else None)
        if key is None:
            continue
        sp = specs[nm]
        air = (rho * sum(mbits(x) for x in sp["bu"]) + sum(mbits(x) for x in sp["bd"])) / L
        fam[key].append((air, e["akl"]))
        base = nm[:-3] if nm[:-3] in info else nm
        k_ = int(nm.split("-a")[1].split("k")[0])
        if 16 <= k_ <= 20 and base in info and (key == "rho1" or rho == 4.0):
            ratios.append(e["akl"] / info[base]["sum_kl"])
    out = {}
    for t in (0.05, 0.1, 0.2):
        a1, ar = b_at(fam["rho1"], t), b_at(fam["rho"], t)
        out[str(t)] = dict(airtime_equal=a1, airtime_rho=ar, saving=1 - ar / a1)
    out["ratio_test_to_sum_16_20k"] = [min(ratios), max(ratios)] if ratios else None
    return out


# ------------------------------------------------------------------------------------------- derived numbers


def bits_up_dn(conds, nm, model="olmoe"):
    """Uplink bits (side bits included) and downlink bits per token and layer of an evaluated configuration, read from
    its metadata; fp16 (ref) is 16 d bits per hop without side bits, as in system_numbers()."""
    L, d = LAYERS[model], DIM[model]
    if nm == "ref":
        return 16.0 * d, 16.0 * d
    edir = eval_dir(model)
    meta = json.load(open(os.path.join(edir, nm, "mmlu_meta.json")))
    return (meta["bits_up"] + meta["bits_side"]) / L, meta["bits_dn"] / L


def prefill_compute():
    """Computation of one layer for a 512-token prompt (s), from the V100 timings of timing/layers.json (CUDA graph): attention
    prefill of 512 tokens, router of 512 tokens, and 64 experts with 64 tokens each (512 tokens x 8 of 64 experts)."""
    tp = os.path.join(RES, "timing", "layers.json")
    items = json.load(open(tp))["items"]
    att = [x["graph_us"] for x in items if x["name"] == "attention prefill 512" and x["B"] == 1][0]
    rtr = [x["graph_us"] for x in items if x["name"] == "gate" and x["n_tokens"] == 512][0]
    exp = [x["graph_us"] for x in items if x["name"] == "expert FFN (one expert)" and x["n_tokens"] == 64][0]
    return (att + rtr + 64 * exp) * 1e-6, tp


def derived_numbers(conds, ops, n=512, W=20e6, ta=0.5e-3, nu=10.0, snrs=(0, 5, 10, 15, 20, 25)):
    # (1) Section VI-C: savings of the prediction and the feedback after the rotation and the allocation (Table I rows)
    for model in ("olmoe", "granite"):
        B = lambda f: OUT[f"{model}.B0.1.{f}"]["value"]  # noqa: E731
        put(f"{model}.ladder", dict(
            pred_fb_mirrored=1 - B("TokDelta") / B("mirror + allocation"),
            pred_fb_memoryless=1 - B("memoryless + prediction + allocation + feedback") / B("memoryless + allocation"),
            vs_memoryless_all_parts=1 - B("TokDelta") / B("memoryless + prediction + allocation + feedback"),
            vs_group_int=1 - B("TokDelta") / B("group int (memoryless)")), f"{model}.B0.1.* (Table I)")
    # (2) Section I: airtime of a 512-token prompt in fp16 against the computation of the 16 layers (V100)
    L, d = LAYERS["olmoe"], DIM["olmoe"]
    R = W * math.log2(1 + 10 ** (10.0 / 10))
    comp_layer, tp4 = prefill_compute()
    air = n * 2 * L * 16 * d / R
    assert abs(comp_layer - (P_ATT + P_ROUTER + P_EXP)) < 1e-6, "timings differ from the constants"  # rounded to 0.1 us
    put("sys.p1", dict(airtime_s=air, compute_ms=L * comp_layer * 1e3, ratio=air / (L * comp_layer)), tp4)
    # (3) Section VI-D: share of the airtime in the prefill at 10 dB with equal rates
    share = {}
    for fam, nm in ops.items():
        v = OUT[f"sys.{fam}"]["value"]
        share[fam] = n * v["bits_layer"] * L / R / v["prefill_s"]
    put("sys.airtime_share", share, "sys.* above")
    # (4) Section VI-D: uplink SNR at which the uplink is rho times slower than a 20-dB downlink of the same bandwidth
    se = math.log2(1 + 10 ** (20.0 / 10))
    put("sys.uplink_snr_db", {f"{r:g}": 10 * math.log10(2 ** (se / r) - 1) for r in (4.0, 16.0)},
        "R = W log2(1 + SNR), equal bandwidths, downlink SNR 20 dB")
    # (5) Table II: airtime per token and layer (units of the airtime of one downlink bit) at rho = 16, from rho_test
    t2 = OUT["olmoe.rho_test.16"]["value"]
    put("olmoe.table2", {t: dict(equal=t2[t]["airtime_equal"], rho16=t2[t]["airtime_rho"], saving=t2[t]["saving"])
                            for t in ("0.05", "0.1", "0.2")}, OUT["olmoe.rho_test.16"]["src"])
    # (6) Section VI-D, Fig. 8 dashed: uplink rate a quarter of the downlink rate at every downlink SNR
    tp = os.path.join(RES, "timing", "coding.json")
    tim = json.load(open(tp))
    g = lambda k: tim[k]["graph"] * 1e-6  # noqa: E731
    code_pre = {"fp16": 0.0, "uplink only": g("quant_G4_n512"), "group int (memoryless)": 2 * g("quant_G4_n512"),
                "TokDelta": 2 * g("quant_H4_n512") + g("pred_up_n512") + g("pred_dn_n512")}
    cand = {"fp16": "fp16", "uplink only": "uplink only", "group int (memoryless)": "group int (memoryless)",
            "TokDelta": "TokDelta (rho 4)"}
    rho = 4.0
    asym = {}
    for fam, cf in cand.items():
        ok = []
        for nm, e in conds.items():
            if e["family"] != cf or e["akl"] > 0.1 or e["dbar"] < -1.0:
                continue
            bu, bd = bits_up_dn(conds, nm)
            ok.append((rho * bu + bd, nm, bu, bd))
        air_dn_units, nm, bu, bd = min(ok)
        cp = code_pre[fam]
        rows = []
        for snr in snrs:
            Rd = W * math.log2(1 + 10 ** (snr / 10))
            Ru = Rd / rho
            t_air = L * (bu / Ru + bd / Rd)                       # airtime of one token over the 2L hops (s)
            pre = L * (P_ATT + cp + P_ROUTER + P_EXP + cp + 2 * ta) + n * t_air
            rows.append(dict(snr=snr, prefill_s=pre, users=1.0 / (nu * t_air)))
        at10 = [r_ for r_ in rows if r_["snr"] == 10][0]
        asym[fam] = dict(config=nm, bits_up_layer=bu, bits_dn_layer=bd, airtime_dn_units=air_dn_units,
                         prefill_s=at10["prefill_s"], users=at10["users"], rows=rows)
    put("sys.rho4", asym, [tp, os.path.join(eval_dir("olmoe"), "*", "mmlu_meta.json")])
    put("sys.rho4_derived", dict(
        prefill_saving_vs_group_int=1 - asym["TokDelta"]["prefill_s"] / asym["group int (memoryless)"]["prefill_s"],
        prefill_saving_vs_fp16=1 - asym["TokDelta"]["prefill_s"] / asym["fp16"]["prefill_s"],
        users_ratio_vs_fp16=asym["TokDelta"]["users"] / asym["fp16"]["users"],
        uplink_bits_saving_vs_group_int=1 - asym["TokDelta"]["bits_up_layer"] / asym["group int (memoryless)"]["bits_up_layer"],
        downlink_bits_saving_vs_group_int=1 - asym["TokDelta"]["bits_dn_layer"] / asym["group int (memoryless)"]["bits_dn_layer"],
        # comparison with equal rates
        users_ratio_vs_group_int=asym["TokDelta"]["users"] / asym["group int (memoryless)"]["users"],
        prefill_saving_vs_uplink_only=1 - asym["TokDelta"]["prefill_s"] / asym["uplink only"]["prefill_s"],
        rho1_users_ratio_vs_group_int=OUT["sys.TokDelta"]["value"]["users"] / OUT["sys.group int (memoryless)"]["value"]["users"],
        rho1_prefill_saving_vs_uplink_only=1 - OUT["sys.TokDelta"]["value"]["prefill_s"] / OUT["sys.uplink only"]["value"]["prefill_s"]),
        "sys.rho4")


# ------------------------------------------------------------------------------------------- model checks
def noise_model_numbers(model="olmoe", bits=(3, 4, 5, 6, 8), G=128):
    """Sections IV-B and VI-C: measured error energy of the single-hop probes with prediction and rotation
    (psingle, kind H, the predicted link) against (1 - 1/G) phi / (12 M_b^2) relative to the input energy, where M_b =
    2^(b-1) - 1 and phi is the peak factor of the rotated innovation of the same link (pstats ia_peakH or im_peakH)."""
    pdir = probe_dir(model)
    ps = json.load(open(os.path.join(pdir, "pstats.json")))["pstats"]["layers"]
    ratios = []
    for p in sorted(glob.glob(os.path.join(pdir, "psingle_*of*.json"))):
        for r in json.load(open(p))["rows"]:
            if r["scheme"] != "mirror" or r["kind"] != "H" or r["bits"] not in bits:
                continue
            if not ((r["dir"] == "up" and r.get("pred_u")) or (r["dir"] == "dn" and r.get("pred_d"))):
                continue
            phi = ps[r["layer"]]["ia_peakH" if r["dir"] == "up" else "im_peakH"]
            mb = 2 ** (r["bits"] - 1) - 1
            ratios.append(r["dist"]["rel"] / ((1 - 1 / G) * phi / (12 * mb * mb)))
    dev = max(abs(x - 1) for x in ratios)
    put(f"{model}.noise_model", dict(n=len(ratios), ratio_min=min(ratios), ratio_max=max(ratios), max_dev=dev,
                                     within_pct=math.ceil(dev * 1000) / 10), [pdir + "/psingle_*of*.json",
                                                                              pdir + "/pstats.json"])


def greedy_step_numbers(lo=8000.0, hi=20000.0):
    """Section V-B: airtime added by every move of the greedy pass over the hulls of the OLMoE table for equal rates, in
    bits per token and layer, between the visited points from lo to hi bits per token and layer (the gap bound of a
    budget between two visited points), and the largest move over the whole pass. Uses the table, hull and greedy pass
    of offline_checks.py (the same functions as its greedy-against-dynamic-programming check)."""
    from . import offline_checks as OC
    t, _ = OC.tables()
    tab = OC.best(t)
    keys = sorted(tab)
    fr = OC.greedy(tab, {k: 1.0 for k in keys})
    cost = [c / OC.L for c, _, _ in fr]
    steps = [cost[i + 1] - cost[i] for i in range(len(fr) - 1) if lo <= cost[i] <= hi and lo <= cost[i + 1] <= hi]
    put("olmoe.greedy_steps", dict(n_steps=len(steps), step_min=min(steps), step_max=max(steps),
                                   step_max_whole_pass=max(cost[i + 1] - cost[i] for i in range(len(fr) - 1))),
        "offline_checks.tables, best, greedy (rho = 1)")
