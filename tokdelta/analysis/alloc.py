# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Bit allocation over the 2L hops from the single-hop calibration probes (numpy only).

Model (Section V): the joint divergence is predicted by the sum of the single-hop divergences D_k(b_k) of the hop table.
Problem: minimize sum_k tau_k bits(b_k) subject to sum_k D_k(b_k) <= budget, b_k over the modes and bit widths of the
table plus fp16. Algorithm: per hop the lower convex hull of (weighted bits, divergence); greedy marginal analysis from
the cheapest point, always taking the hull step with the largest divergence reduction per weighted bit. The visited
points are the lower convex hull of the achievable (weighted bits, summed divergence) set.
The bit units of the allocation targets use d = 2048 for both models (msg_bits).
"""
import json

D = 2048
GROUP = 128
BITS = (2, 3, 4, 5, 6, 8)


def msg_bits(b):
    if isinstance(b, str):
        b = int(b.lstrip("PGHX"))
    return 16 * D if b >= 16 else D * b + (D // GROUP) * 16


def table_mixed(rows, scheme, kinds=("G", "H"), n_layers=16, prows=None, pkinds=(), pdirs=("up", "dn")):
    """Per link the options 'G<b>' and 'H<b>' (and 'X16' = fp16) with their single-link KL; the memoryless downlink
    reuses the mirror downlink probes. prows: predictive single-link probes (psingle, mirror), added as 'PG<b>' and
    'PH<b>' for the kinds in pkinds and the directions in pdirs (the memoryless scheme predicts only its downlink,
    whose single-link probe equals the mirror one). Returns keys, kl[key][label]."""
    keys = [("up", l) for l in range(n_layers)] + [("dn", l) for l in range(n_layers)]
    kl = {k: {"X16": 0.0} for k in keys}
    for r in (prows or []):
        if r["kind"] in pkinds and r["dir"] in pdirs:
            kl[(r["dir"], r["layer"])][f"P{r['kind']}{r['bits']}"] = r["kl"]
    for r in rows:
        if r["kind"] not in kinds:
            continue
        if r["dir"] == "dn" and r["scheme"] != "mirror":
            continue
        if r["dir"] == "up" and r["scheme"] != scheme:
            continue
        kl[(r["dir"], r["layer"])][f"{r['kind']}{r['bits']}"] = r["kl"]
    return keys, kl


def load_single(paths):
    rows = []
    for p in paths:
        rows += json.load(open(p))["rows"]
    return rows


def table(rows, scheme, kind, n_layers=16):
    """KL[(dir, l)][b] for a scheme ('mirror' or 'memoryless'); the memoryless downlink links reuse the mirror
    downlink probes (identical forwards). Also the measured squared error per token D[(dir, l)][b]."""
    kl, dist = {}, {}
    for r in rows:
        if r["kind"] != kind:
            continue
        sch = r["scheme"]
        if r["dir"] == "dn" and sch == "mirror":
            use = [scheme]
        elif sch == scheme and r["dir"] == "up":
            use = [scheme]
        else:
            continue
        key = (r["dir"], r["layer"])
        kl.setdefault(key, {})[r["bits"]] = r["kl"]
        dist.setdefault(key, {})[r["bits"]] = r["dist"]["mse"]
    keys = [("up", l) for l in range(n_layers)] + [("dn", l) for l in range(n_layers)]
    for k in keys:
        kl[k][16] = 0.0
        dist[k][16] = 0.0
    return keys, kl, dist


def hull(points):
    """Lower convex hull of (x, y) points sorted by x, keeping only points that decrease y."""
    pts = sorted(points, key=lambda p: (p[0], p[1]))
    mono = []
    for x, y, b in pts:
        if mono and y >= mono[-1][1]:
            continue
        mono.append((x, y, b))
    h = []
    for p in mono:
        while len(h) >= 2:
            (x1, y1, _), (x2, y2, _) = h[-2], h[-1]
            if (y2 - y1) * (p[0] - x1) >= (p[1] - y1) * (x2 - x1):
                h.pop()
            else:
                break
        h.append(p)
    return h


def greedy_frontier(keys, kl, tau, bits_allowed=None):
    """tau: dict key -> weight per bit. Returns the list of (weighted bits, sum KL, allocation dict key -> b).
    bits_allowed: labels to use (default: every label in the table)."""
    H = {}
    for k in keys:
        labs = list(kl[k]) if bits_allowed is None else [b for b in bits_allowed if b in kl[k]]
        pts = [(tau[k] * msg_bits(b), kl[k][b], b) for b in labs]
        H[k] = hull(pts)
    pos = {k: 0 for k in keys}
    cur = {k: H[k][0][2] for k in keys}
    W = sum(H[k][0][0] for k in keys)
    K = sum(H[k][0][1] for k in keys)
    out = [(W, K, dict(cur))]
    while True:
        best, bk = None, None
        for k in keys:
            i = pos[k]
            if i + 1 < len(H[k]):
                dx = H[k][i + 1][0] - H[k][i][0]
                dy = H[k][i][1] - H[k][i + 1][1]
                s = dy / dx
                if best is None or s > best:
                    best, bk = s, k
        if bk is None:
            break
        i = pos[bk]
        W += H[bk][i + 1][0] - H[bk][i][0]
        K -= H[bk][i][1] - H[bk][i + 1][1]
        pos[bk] = i + 1
        cur[bk] = H[bk][i + 1][2]
        out.append((W, K, dict(cur)))
    return out


def pick_bits(frontier, target, tau_bits=None):
    """Frontier point whose unweighted total bits are closest to target (tau_bits: function alloc -> bits)."""
    best = None
    for w, k, a in frontier:
        b = tau_bits(a) if tau_bits else w
        if best is None or abs(b - target) < abs(best[0] - target):
            best = (b, k, a)
    return best
