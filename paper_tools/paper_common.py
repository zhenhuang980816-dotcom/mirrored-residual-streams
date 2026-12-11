# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Access to the recomputed numbers, the raw records and the plotted values for paper_numbers.py and the tables.

All paths are relative to paper_results/ (environment variable TOKDELTA_RESULTS).
"""
import glob
import json
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("TOKDELTA_RESULTS", os.path.normpath(os.path.join(HERE, "..", "paper_results")))
DERIVED = os.path.join(RES, "derived")
L_ = {"olmoe": 16, "granite": 32}
D_ = {"olmoe": 2048, "granite": 1536}
_C = {}


def RAW(rel):
    """a json file of paper_results/"""
    if rel not in _C:
        with open(os.path.join(RES, rel)) as fh:
            _C[rel] = json.load(fh)
    return _C[rel]


def JSONL(rel):
    k = "jsonl:" + rel
    if k not in _C:
        with open(os.path.join(RES, rel)) as fh:
            _C[k] = [json.loads(x) for x in fh if x.strip()]
    return _C[k]


def NUM():
    return RAW("derived/numbers.json")


def K(path):
    """value of a key of numbers.json; '/' separates the key from the parts inside its value"""
    parts = path.split("/")
    v = NUM()[parts[0]]["value"]
    for p in parts[1:]:
        v = v[int(p)] if isinstance(v, list) else v[p]
    return v


def CONDS(m):
    return RAW(f"derived/conds_{m}.json")


def COND(m, n):
    """unrounded bits, accuracy change, answer divergence and family of an evaluated configuration"""
    return CONDS(m)[n]


def FAMILY(m, fam):
    """configuration names of a scheme"""
    return sorted(n for n, e in CONDS(m).items() if e["family"] == fam)


def CFG(m):
    return RAW(f"models/{m}.json")["config"]


def ST():
    return RAW("models/olmoe.json")["params"]


# ------------------------------------------------------------------------------------------------ tables I and II
def B01(m, s):
    return K(f"{m}.B0.1.{s}")


def GI(m):
    return B01(m, "group int (memoryless)")


def CH(m, b):
    """change of B_0.1 against memoryless group int in %"""
    return (b / GI(m) - 1) * 100


def SV(m, b):
    """saving of B_0.1 against memoryless group int in %"""
    return (1 - b / GI(m)) * 100


LADDER_KEYS = {
    "mir": ["mirror, group int", "mirror + rotation, uniform", "mirror + allocation", "TokDelta without feedback",
            "TokDelta"],
    "mem": ["group int (memoryless)", "memoryless + rotation, uniform", "memoryless + allocation",
            "memoryless + prediction + allocation", "memoryless + prediction + allocation + feedback"],
}


def LADDER(m, split):
    return [B01(m, k) for k in LADDER_KEYS[split]]


def P2DIV(n):
    return n & (-n)


# ------------------------------------------------------------------------------------------------ probes
def PSL(m="olmoe"):
    return RAW(f"{m}/probe/pstats.json")["pstats"]["layers"]


def PSA(field, m="olmoe"):
    return [r[field] for r in PSL(m)]


def SMALLEST(vals, n):
    """1-based layers of the n smallest values"""
    return set(sorted(range(1, len(vals) + 1), key=lambda i: vals[i - 1])[:n])


def XHW():
    return RAW("olmoe/probe/xhw.json")["xhw"]


def HOP4():
    """4-bit single-hop KL of the mirrored split with rotation and prediction: {(link, layer 1-based): kl}"""
    if "hop4" not in _C:
        from tokdelta.analysis import numbers as RI
        t = RI.hop_table("olmoe", "H", True)
        _C["hop4"] = {(dr, l + 1): t[("mirror", dr, l)][4] for dr in ("up", "dn") for l in range(16)}
    return _C["hop4"]


def KLXY(m):
    """summed single-hop divergence and joint divergence of the calibration configurations (as numbers.calib_numbers)"""
    from tokdelta.analysis import numbers as RI
    L = RI.LAYERS[m]
    pdir = RI.probe_dir(m)
    kinds = KINDS(m, "single_*of*.json")
    tabs = {(k, pr): RI.hop_table(m, k, pr) for k in kinds for pr in (False, True)}
    xs, ys = [], []
    for r in json.load(open(os.path.join(pdir, "joint.json")))["rows"]:
        if r["kind"] not in kinds:
            continue
        xs.append(sum(RI.hop_kl(tabs[(r["kind"], False)], None, r["scheme"], "up", l, r["bu"][l], False)
                      + RI.hop_kl(tabs[(r["kind"], False)], None, r["scheme"], "dn", l, r["bd"][l], False)
                      for l in range(L)))
        ys.append(r["kl"])
    for r in json.load(open(os.path.join(pdir, "pjoint.json")))["rows"]:
        tn, tp = tabs[(r["kind"], False)], tabs[(r["kind"], True)]
        s = 0.0
        for l in range(L):
            s += RI.hop_kl(tn, tp, r["scheme"], "up", l, r["bu"][l], r["pred_u"])
            s += RI.hop_kl(tn, tp, r["scheme"], "dn", l, r["bd"][l], r["pred_d"])
        xs.append(s)
        ys.append(r["kl"])
    return xs, ys


def KLSPEAR(m):
    from tokdelta.analysis import offline_checks as OC
    xs, ys = KLXY(m)
    return OC.spearman(np.array(xs), np.array(ys))


def KINDS(m, pat):
    return sorted({r["kind"] for p in glob.glob(os.path.join(RES, m, "probe", pat))
                   for r in json.load(open(p))["rows"]})


def PEF(m):
    """pefjoint divergences grouped by base configuration: {base: {'u-d' weights: kl}}"""
    g = {}
    for r in RAW(f"{m}/probe/pefjoint.json")["rows"]:
        base, ef = f"{r['scheme']}:{r['kind']}:{r['name']}".rsplit("-ef", 1)
        g.setdefault(base, {})[ef] = r["kl"]
    return g


def PEFBASES(m, scheme="mirror"):
    return len([b for b in PEF(m) if b.startswith(scheme + ":")])


def GTIME():
    return RAW("timing/greedy.json")


# ------------------------------------------------------------------------------------------------ figures
def FIG():
    return RAW("derived/figure_data.json")


def FSER(fig, panel, key, cond=None, erasure=None):
    for s in FIG()[fig][panel]["series"]:
        if s["key"] == key and (cond is None or s.get("condition") == cond) and \
                (erasure is None or s.get("erasure") == erasure):
            return s
    raise KeyError((fig, panel, key, cond))


def FY(s, x):
    return s["y"][[float(v) for v in s["x"]].index(float(x))]


def XING(xs, ys, t):
    """first crossing of level t by the rising curve (xs, ys), interpolated in log x"""
    for i in range(1, len(xs)):
        y0, y1 = ys[i - 1], ys[i]
        if y0 < t <= y1:
            w = (t - y0) / (y1 - y0)
            return math.exp(math.log(xs[i - 1]) + w * (math.log(xs[i]) - math.log(xs[i - 1])))
    return float("nan")


def ABOVE_AFTER(xs, ys, t):
    x0 = XING(xs, ys, t)
    return all(y >= t for x, y in zip(xs, ys) if x >= x0)


# ------------------------------------------------------------------------------------------------ allocation, system
def ALLOC_BITS(m):
    return [e["bits"] for n, e in CONDS(m).items() if re.search(r"-a\d+k", n)]


def SAVE1(base):
    return 1 - K("sys.TokDelta/prefill_s") / K(f"sys.{base}/prefill_s")


def SAVE4(base):
    return 1 - K("sys.rho4/TokDelta/prefill_s") / K(f"sys.rho4/{base}/prefill_s")


def URATIO_FIG(cond):
    a, b = FSER("fig_sys", "b", "TokDelta", cond), FSER("fig_sys", "b", "fp16", cond)
    return [x / y for x, y in zip(a["y"], b["y"])]


def TXT(rel):
    """a source file of the release (relative to the release root)"""
    with open(os.path.join(HERE, "..", rel), encoding="utf-8") as fh:
        return fh.read()


# ------------------------------------------------------------------------------------------------ further helpers
def SIG(f, name):
    import inspect
    return inspect.signature(f).parameters[name].default


def OP(m, f):
    """cheapest configuration of a scheme with answer divergence at most 0.1"""
    return K(f"{m}.op.{f}")


def ELL(b, d=2048):
    return 16 * d if b >= 16 else d * b + 16 * d // 128


def DECR(v):
    return all(b < a for a, b in zip(v, v[1:]))


def SAMPLE():
    """group maxima of one token in layer 9 (index 8) of the calibration texts"""
    return RAW("olmoe/probe/pstats.json")["pstats"]["sample"]["L8"]


def STANDOUT(v, f=1.5):
    med = float(np.median(v))
    return sum(1 for x in v if x > f * med)


def SIXHOPS():
    return {tuple(s["hop"]): FY(s, 4.0) for s in FIG()["fig_calib"]["a"]["series"]}


def PEFOK(m):
    return all(all(v < e["0-0"] for ef, v in e.items() if ef != "0-0") for e in PEF(m).values())


def PEFARGMIN(m):
    g = [e for b, e in PEF(m).items() if b.startswith("mirror:")]
    pairs = set.intersection(*[set(e) for e in g])
    score = {p: float(np.mean([math.log(e[p]) for e in g])) for p in pairs}
    return min(score, key=score.get)


def INFOARGMIN(rel):
    s = RAW(rel)["scores_mirror"]
    return min(s, key=s.get)


def E1P(m):
    """erasure probabilities of the six settings (fractions)"""
    cfg = next(iter(K(f"erasure.{m}/akl")))
    return [float(s[1:]) for s in K(f"erasure.{m}/akl/{cfg}") if s != "0"]


def ERED(m, td, bl):
    """reductions (%) of the answer divergence of bl by td over the six erasure settings"""
    a = K(f"erasure.{m}/akl")
    return [100 * (1 - a[td][s] / a[bl][s]) for s in a[bl] if s != "0"]


def SAVES1():
    return [SAVE1(b) for b in ("fp16", "uplink only", "group int (memoryless)")]


def SHARE_EQ(name):
    e = K(f"sys.{name}")
    return 512 * e["bits_layer"] * 16 / (K("sys.rate_mbps") * 1e6) / e["prefill_s"]


def UPLINK_SNR(rho, snr_dn_db=20.0):
    return 10 * math.log10((1 + 10 ** (snr_dn_db / 10)) ** (1 / rho) - 1)


def GROWS(bases=("fp16", "group int (memoryless)")):
    """the prefill saving and the user ratio of TokDelta against every base grow from rho = 1 to rho = 4"""
    ok = True
    for b in bases:
        s1, s4 = SAVE1(b), SAVE4(b)
        u1 = K("sys.TokDelta/users") / K(f"sys.{b}/users")
        u4 = K("sys.rho4/TokDelta/users") / K(f"sys.rho4/{b}/users")
        ok &= s4 > s1 and u4 > u1
    return bool(ok)


def URATIO_R4():
    a, b = K("sys.rho4/TokDelta/rows"), K("sys.rho4/fp16/rows")
    return [x["users"] / y["users"] for x, y in zip(a, b)]


def SELGI(rho, m="olmoe"):
    """least-airtime group int configuration with accuracy change >= -1% and answer divergence <= 0.1"""
    def ud(c):
        g = re.fullmatch(r"mem-G(\d+)-(\d+)", c)
        return ELL(int(g.group(1)), D_[m]) + 176, ELL(int(g.group(2)), D_[m])
    ok = [c for c in FAMILY(m, "group int (memoryless)") if COND(m, c)["akl"] <= 0.1 and COND(m, c)["dbar"] >= -1]
    return min(ok, key=lambda c: rho * ud(c)[0] + ud(c)[1])


def SELFAM(fam, m="olmoe"):
    ok = [c for c in FAMILY(m, fam) if COND(m, c)["akl"] <= 0.1 and COND(m, c)["dbar"] >= -1]
    return min(ok, key=lambda c: COND(m, c)["bits"])


def BITS_IN(m, fam, pat):
    """integers matched by pat in the configuration names of a scheme"""
    return sorted({int(x) for c in FAMILY(m, fam) for x in re.findall(pat, c)})
