# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Offline checks on the calibration probes of OLMoE (numpy only), for the closure between the analysis and the
experiments (Sections IV to VI). Called by recompute.py; the results go to numbers.json under offline.*.

(1) decay rates beta_k of the hops of TokDelta (fit of log2 KL over b = 3..6) and the share of hops below 2;
(2) Proposition 2(c) against the measured table: at the summed hop divergence of every TokDelta allocation, the mean bit
    width of the greedy allocation against the uniform width with the same summed divergence (interpolated linearly in b
    on log sum KL), and the prediction (1/beta) log2(A/G) of Proposition 2(c);
(3) Proposition 2(a): share of the uplink hops in the summed divergence of the allocations for rho = 1 and rho = 4;
(4) the error-feedback configurations of pefjoint.json against the no-feedback line of the 126 joint configurations;
(5) greedy on the convex hulls against the exact optimum of the multiple-choice knapsack (dynamic programming over the
    message sizes) at the same airtime;
(6) consistency of the single-hop divergences over the four calibration sources (Spearman rank correlation);
(7) the relaxed solution of Proposition 2 at the budgets of the allocations: smallest bit width over the hops.
"""
import glob
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("TOKDELTA_RESULTS", os.path.normpath(os.path.join(HERE, "..", "..", "paper_results")))
SPECS = os.path.join(RES, "specs")
PROBE = os.path.join(RES, "olmoe", "probe")
L, D, G = 16, 2048, 128
BITS = (2, 3, 4, 5, 6, 8)
OUT = {}


def msg(b):
    return 16 * D if b >= 16 else D * b + 16 * D // G


def rows(pattern):
    out = []
    for p in sorted(glob.glob(os.path.join(PROBE, pattern))):
        out += json.load(open(p))["rows"]
    return out


def tables():
    """Single-hop KL of the mirror per mode: {(dir, l): {mode: {b: kl}}} for modes G, H (single) and PG, PH (psingle),
    and the per-source KL of PH."""
    t, src = {}, {}
    for r in rows("single_*of*.json"):
        if r["scheme"] == "mirror":
            t.setdefault((r["dir"], r["layer"]), {}).setdefault(r["kind"], {})[r["bits"]] = r["kl"]
    for r in rows("psingle_*of*.json"):
        if r["scheme"] != "mirror":
            continue
        if not ((r["dir"] == "up" and r.get("pred_u")) or (r["dir"] == "dn" and r.get("pred_d"))):
            continue
        t.setdefault((r["dir"], r["layer"]), {}).setdefault("P" + r["kind"], {})[r["bits"]] = r["kl"]
        if r["kind"] == "H":
            src.setdefault((r["dir"], r["layer"]), {})[r["bits"]] = r["per_source"]["kl"]
    return t, src


def best(t):
    """min over the modes: {(dir, l): {b: kl}} with b = 16 exact."""
    out = {}
    for k, modes in t.items():
        out[k] = {b: min(m[b] for m in modes.values() if b in m) for b in BITS}
        out[k][16] = 0.0
    return out


def hull(points):
    """lower convex hull of (cost, kl) with kl decreasing in cost"""
    pts = sorted(points)
    h = []
    for p in pts:
        if h and p[1] >= h[-1][1]:
            continue
        while len(h) >= 2:
            (x1, y1), (x2, y2) = h[-2], h[-1]
            if (y2 - y1) * (p[0] - x1) >= (p[1] - y1) * (x2 - x1):   # h[-1] above the chord
                h.pop()
            else:
                break
        h.append(p)
    return h


def greedy(tab, tau):
    """frontier of (airtime, summed kl, widths) traced by the greedy pass over the hulls"""
    keys = sorted(tab)
    hulls = {k: [(c, v) for c, v in hull([(tau[k] * msg(b), tab[k][b]) for b in list(BITS) + [16]])] for k in keys}
    width = {k: {tau[k] * msg(b): b for b in list(BITS) + [16]} for k in keys}
    pos = {k: 0 for k in keys}
    cost = sum(hulls[k][0][0] for k in keys)
    kl = sum(hulls[k][0][1] for k in keys)
    fr = [(cost, kl, {k: width[k][hulls[k][0][0]] for k in keys})]
    while True:
        cand = [((hulls[k][pos[k]][1] - hulls[k][pos[k] + 1][1]) / (hulls[k][pos[k] + 1][0] - hulls[k][pos[k]][0]), k)
                for k in keys if pos[k] + 1 < len(hulls[k])]
        if not cand:
            break
        _, k = max(cand)
        c0, v0 = hulls[k][pos[k]]
        pos[k] += 1
        c1, v1 = hulls[k][pos[k]]
        cost += c1 - c0
        kl += v1 - v0
        fr.append((cost, kl, {kk: width[kk][hulls[kk][pos[kk]][0]] for kk in keys}))
    return fr


def dp_opt(tab, budget_units, unit=128):
    """exact min summed kl with sum of message sizes (in units of 128 bits, rho = 1) at most budget_units"""
    keys = sorted(tab)
    INF = float("inf")
    best_ = np.full(budget_units + 1, INF)
    best_[0] = 0.0
    for k in keys:
        nxt = np.full(budget_units + 1, INF)
        for b in list(BITS) + [16]:
            c = msg(b) // unit
            if c > budget_units:
                continue
            cand = np.full(budget_units + 1, INF)
            cand[c:] = best_[:budget_units + 1 - c] + tab[k][b]
            nxt = np.minimum(nxt, cand)
        best_ = nxt
    return float(np.min(best_))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main(out=None):
    """Fills OUT; with out, also writes it to out (json)."""
    t, src = tables()
    tab = best(t)
    keys = sorted(tab)
    ph = {k: t[k]["PH"] for k in keys}
    # (1) decay rates of the hops of TokDelta (PH)
    beta = {k: -np.polyfit([3, 4, 5, 6], np.log2([ph[k][b] for b in (3, 4, 5, 6)]), 1)[0] for k in keys}
    bv = np.array(list(beta.values()))
    OUT["beta"] = dict(min=float(bv.min()), max=float(bv.max()), median=float(np.median(bv)),
                       n_below_2=int((bv < 2).sum()), n=len(bv))
    v4 = np.array([ph[k][4] for k in keys])
    am_gm = float(v4.mean() / math.exp(np.log(v4).mean()))
    OUT["prop2c_prediction_bits"] = math.log2(am_gm) / float(np.median(bv))
    # (2) greedy against uniform on the measured table (rho = 1)
    fr = greedy(tab, {k: 1.0 for k in keys})
    uni = {b: sum(tab[k][b] for k in keys) for b in BITS}
    info = {}
    for f in ("olmoe_palloc_info.json", "olmoe_palloc2_info.json"):
        p = os.path.join(SPECS, f)
        if os.path.exists(p):
            info.update(json.load(open(p)))
    closure = []
    for nm in sorted(n for n in info if n.startswith("mir-P-a") and "-r4" not in n):
        dbar = info[nm]["sum_kl"]
        mean_b = info[nm]["bits_layer"] / 2 / D - 16 / G          # entries bits per hop without the scale bits
        bs = [b for b in BITS]
        ub = None
        for b0, b1 in zip(bs[:-1], bs[1:]):
            if uni[b0] >= dbar >= uni[b1]:
                w = (math.log(uni[b0]) - math.log(dbar)) / (math.log(uni[b0]) - math.log(uni[b1]))
                ub = b0 + w * (b1 - b0)
        closure.append(dict(name=nm, sum_kl=dbar, mean_width=mean_b, uniform_width=ub,
                            saving=None if ub is None else ub - mean_b))
    OUT["prop2c_table"] = closure
    # (3) shares of the uplink hops in the summed divergence for rho = 1 and rho = 4
    sp = {}
    for f in ("olmoe_palloc.json", "olmoe_palloc2.json", "olmoe_pefalloc.json"):
        p = os.path.join(SPECS, f)
        if os.path.exists(p):
            sp.update(json.load(open(p)))

    def width(e):
        return 16 if e == 16 else int(str(e).lstrip("PGHX"))

    def mode(e):
        s_ = str(e).rstrip("0123456789")
        return s_ if s_ else None

    shares = {}
    for a1, a4 in (("mir-P-a16k", "mir-P-a16k-r4-ef"), ("mir-P-a18k", "mir-P-a18k-r4-ef"),
                   ("mir-P-a20k-ef", "mir-P-a20k-r4-ef")):
        if a1 not in sp or a4 not in sp:
            continue
        row = {}
        for nm in (a1, a4):
            s_ = sp[nm]
            du = sum(t[("up", l)][mode(s_["bu"][l])][width(s_["bu"][l])] for l in range(L))
            dd = sum(t[("dn", l)][mode(s_["bd"][l])][width(s_["bd"][l])] for l in range(L))
            row[nm] = dict(up_share=du / (du + dd), sum_kl=du + dd,
                           mean_up=float(np.mean([width(x) for x in s_["bu"]])),
                           mean_dn=float(np.mean([width(x) for x in s_["bd"]])))
        r1, r4 = row[a1], row[a4]
        odds = (r4["up_share"] / (1 - r4["up_share"])) / (r1["up_share"] / (1 - r1["up_share"]))
        row["odds_ratio_up_vs_dn"] = odds
        row["gap_shift_bits"] = (r4["mean_up"] - r4["mean_dn"]) - (r1["mean_up"] - r1["mean_dn"])
        shares[f"{a1}|{a4}"] = row
    OUT["prop2a_shares"] = shares
    # (4) feedback configurations against the no-feedback line
    jr = json.load(open(os.path.join(PROBE, "joint.json")))["rows"]
    pj = json.load(open(os.path.join(PROBE, "pjoint.json")))["rows"]
    pe = json.load(open(os.path.join(PROBE, "pefjoint.json")))["rows"]

    def hop_sum(r, pred_u, pred_d):
        s_ = 0.0
        for l in range(L):
            for dr, bl, pr in (("up", r["bu"], pred_u), ("dn", r["bd"], pred_d)):
                b = bl[l]
                if b is None or b >= 16:
                    continue
                key = (dr, l)
                if r["scheme"] == "memoryless" and dr == "up":
                    m_ = {x["bits"]: x["kl"] for x in single_rows if x["scheme"] == "memoryless" and x["kind"] == r["kind"]
                          and x["dir"] == "up" and x["layer"] == l}
                    s_ += m_[b]
                    continue
                s_ += t[key][("P" if pr else "") + r["kind"]][b]
        return s_

    single_rows = rows("single_*of*.json")
    xs, ys = [], []
    for r in jr:
        xs.append(hop_sum(r, False, False))
        ys.append(r["kl"])
    for r in pj:
        xs.append(hop_sum(r, r["pred_u"], r["pred_d"]))
        ys.append(r["kl"])
    sl, ic = np.polyfit(np.log(xs), np.log(ys), 1)
    OUT["klfit_no_feedback"] = dict(n=len(xs), slope=float(sl), intercept=float(ic),
                                    ratio_joint_to_sum=[float(min(np.array(ys) / np.array(xs))),
                                                        float(max(np.array(ys) / np.array(xs)))])
    fx, fy, ratio = [], [], {}
    for r in pe:
        s_ = hop_sum(r, r["pred_u"], r["pred_d"])
        pred_line = math.exp(ic + sl * math.log(s_))
        key = f"{r['ef_u']:g}-{r['ef_d']:g}"
        ratio.setdefault(r["scheme"] + ":" + key, []).append(r["kl"] / pred_line)
        if r["ef_u"] or r["ef_d"]:
            fx.append(s_)
            fy.append(r["kl"])
    s2, i2 = np.polyfit(np.log(fx), np.log(fy), 1)
    pr2 = i2 + s2 * np.log(fx)
    r2 = 1 - np.sum((np.log(fy) - pr2) ** 2) / np.sum((np.log(fy) - np.mean(np.log(fy))) ** 2)
    ranks = spearman(fx, fy)
    OUT["feedback_vs_line"] = dict(ratio={k: [float(min(v)), float(max(v))] for k, v in ratio.items()},
                                   n_feedback=len(fx), slope=float(s2), r2=float(r2), spearman=ranks)
    # (5) greedy against the exact optimum at the same airtime (rho = 1)
    gaps = []
    for cost, kl, w in fr:
        units = int(round(cost / 128))
        if units < 32 * (msg(2) // 128) or units > 32 * (msg(8) // 128):
            continue
        opt = dp_opt(tab, units)
        gaps.append((cost / L, kl, opt, (kl - opt) / opt if opt > 0 else 0.0))
    sel = [g for g in gaps if 8000 <= g[0] <= 20000]
    OUT["greedy_vs_dp"] = dict(n_points=len(sel), max_gap=float(max(g[3] for g in sel)),
                               mean_gap=float(np.mean([g[3] for g in sel])),
                               points=[[round(g[0]), g[1], g[2]] for g in sel[:: max(1, len(sel) // 10)]])
    # (6) per-source consistency of the single-hop divergences of TokDelta at 4 bits
    S = np.array([src[k][4] for k in keys])            # (32 hops, 4 sources)
    rho = [[spearman(S[:, i], S[:, j]) for j in range(4)] for i in range(4)]
    off = [rho[i][j] for i in range(4) for j in range(4) if i < j]
    OUT["source_consistency"] = dict(sources=["mmlu", "arc", "hellaswag", "gsm8k"], spearman_min=float(min(off)),
                                     spearman_mean=float(np.mean(off)))
    # (7) relaxed solution of Proposition 2 at the budgets of the allocations
    c = {k: float(np.exp(np.mean([math.log(ph[k][b]) + beta[k] * b * math.log(2) for b in (3, 4, 5, 6)]))) for k in keys}
    relaxed = []
    for row in closure:
        dbar = row["sum_kl"]

        def tot(loglam):
            return sum(D * 1.0 / (math.exp(loglam) * beta[k] * math.log(2)) for k in keys)
        lo, hi = -50.0, 50.0
        for _ in range(200):
            mid = (lo + hi) / 2
            if tot(mid) > dbar:
                lo = mid
            else:
                hi = mid
        lam = math.exp(hi)
        b = [math.log2(lam * c[k] * beta[k] * math.log(2) / D) / beta[k] for k in keys]
        relaxed.append(dict(name=row["name"], min_width=float(min(b)), mean_width=float(np.mean(b))))
    OUT["relaxed_solution"] = relaxed
    # (8) Proposition 2(a) shares predicted with the measured decay rates (tau_up = rho tau_dn)
    iu = sum(1 / beta[("up", l)] for l in range(L))
    idn = sum(1 / beta[("dn", l)] for l in range(L))
    OUT["prop2a_predicted_up_share"] = {str(r): r * iu / (r * iu + idn) for r in (1, 4)}
    # (9) peak factor of Gaussian entries, G times the mean squared maximum of G standard normals (simulation)
    rng = np.random.default_rng(0)
    z = rng.standard_normal((200000, G))
    OUT["gaussian_peak_factor"] = float((z ** 2).max(1).mean())
    # (10) cost of the hop table: seconds per forward pass of the single-hop probes; calibration positions
    secs = [r["sec"] for r in rows("single_*of*.json")] + [r["sec"] for r in rows("psingle_*of*.json")]
    OUT["probe_seconds_per_pass"] = float(np.mean(secs))
    OUT["table_minutes_per_mode"] = float(np.mean(secs)) * 2 * L * len(BITS) / 60
    OUT["calibration_positions"] = int(sum(rows("psingle_*of*.json")[0]["per_source"]["n"]))
    # (11) energy account of the feedback (rotated quantizer, 4 bits on all hops, weights 1 and 1)
    j0 = [r for r in jr if r["scheme"] == "mirror" and r["kind"] == "H" and r["name"] == "uni4"][0]
    e1 = [r for r in json.load(open(os.path.join(PROBE, "ef.json")))["rows"]
          if r["scheme"] == "mirror" and r["kind"] == "H" and r["name"] == "u4d4-ef1-1"][0]
    acct = {}
    for lk in ("dist_up", "dist_dn"):
        acct[lk] = dict(input=sum(x["sig"] for x in e1[lk]) / sum(x["sig"] for x in j0[lk]) - 1,
                        error=sum(x["err"] for x in e1[lk]) / sum(x["err"] for x in j0[lk]) - 1)
    OUT["feedback_energy_change"] = dict(acct, kl_without=j0["kl"], kl_with=e1["kl"])
    # (12) growth of the residual-stream energy across layer 3 (x'_4 against x'_3)
    ps = json.load(open(os.path.join(PROBE, "pstats.json")))["pstats"]["layers"]
    OUT["stream_growth_layer3"] = ps[3]["xp_energy"] / ps[2]["xp_energy"]
    # (13) allocations for rho = 1 .. 16 on the calibration table: at summed divergences 0.05, 0.1 and 0.2, the uplink share
    # of the summed divergence (Proposition 2(a) with the measured decay rates in brackets) and the airtime saving
    # against the allocation for equal rates at the same summed divergence (log-linear interpolation between points)
    def at_kl(fr_, target, rho_):
        pts = [(kl, sum((rho_ if k[0] == "up" else 1.0) * msg(w[k]) for k in keys), w) for c, kl, w in fr_]
        pts.sort(key=lambda x: -x[0])                      # decreasing summed divergence along the frontier
        for (k0, a0, w0), (k1, a1, w1) in zip(pts[:-1], pts[1:]):
            if k0 >= target >= k1:
                wgt = (math.log(k0) - math.log(target)) / (math.log(k0) - math.log(k1))
                share = lambda w: sum(tab[k][w[k]] for k in keys if k[0] == "up") / sum(tab[k][w[k]] for k in keys)  # noqa: E731
                return a0 + wgt * (a1 - a0), share(w0) + wgt * (share(w1) - share(w0))
        return None, None
    sweep = {}
    fr1 = greedy(tab, {k: 1.0 for k in keys})
    for rho in (1, 2, 4, 8, 16):
        frr = greedy(tab, {k: (rho if k[0] == "up" else 1.0) for k in keys})
        row = {}
        for target in (0.05, 0.1, 0.2):
            a_r, sh = at_kl(frr, target, rho)
            a_1, _ = at_kl(fr1, target, rho)
            row[str(target)] = dict(up_share=sh, predicted_share=rho * iu / (rho * iu + idn),
                                    airtime_saving=None if a_r is None or a_1 is None else 1 - a_r / a_1)
        sweep[str(rho)] = row
    OUT["rho_sweep"] = sweep
    # (14) reduction of the summed divergence at equal airtime of the allocation for rho against the one for equal rates
    red = {}
    for rho in (4, 16):
        frr = greedy(tab, {k: (rho if k[0] == "up" else 1.0) for k in keys})
        p1 = sorted((sum((rho if k[0] == "up" else 1.0) * msg(w[k]) for k in keys), kl) for c, kl, w in fr1)
        vals = []
        for c, kl, w in frr:
            if not 0.05 <= kl <= 0.2:
                continue
            a_ = sum((rho if k[0] == "up" else 1.0) * msg(w[k]) for k in keys)
            for (a0, k0), (a1, k1) in zip(p1[:-1], p1[1:]):
                if a0 <= a_ <= a1:
                    wgt = (a_ - a0) / (a1 - a0)
                    vals.append(1 - kl / math.exp(math.log(k0) + wgt * (math.log(k1) - math.log(k0))))
                    break
        red[str(rho)] = dict(mean=float(np.mean(vals)), min=float(min(vals)), max=float(max(vals)), n=len(vals))
    OUT["kl_reduction_equal_airtime"] = red
    if out:
        json.dump(OUT, open(out, "w"), indent=1)
