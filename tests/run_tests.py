# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""CPU unit tests of the coding operators and of the analysis (no model weights needed).

    python tests/run_tests.py

1. quantizer: error energy of the group quantizer against (19) on Gaussian inputs, message size (18), codes;
2. Walsh-Hadamard rotation: orthonormality, exact integer group sums, deterministic inverse;
3. integer predictor: independence of the summation order;
4. Proposition 1(a) to (d) on a toy residual stream with the quantizer and the integer predictors of the release;
5. greedy allocation on the convex hulls against dynamic programming on small hop tables.
"""
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

from tokdelta import detops as DO  # noqa: E402
from tokdelta import predictor as PR  # noqa: E402
from tokdelta import quant as Q  # noqa: E402
from tokdelta.analysis import offline_checks as OC  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")


# ------------------------------------------------------------------------------------------------ 1. quantizer
def test_quantizer():
    torch.manual_seed(0)
    G, d = 128, 2048
    x = torch.randn(4096, d)
    for b in (3, 4, 5, 6, 8):
        xh = Q.gquant(x, b)
        err = ((x - xh) ** 2).sum(1) / (x ** 2).sum(1)
        v = x.reshape(-1, d // G, G)
        phi = G * (v ** 2).amax(-1).sum(-1) / (x ** 2).sum(1)
        mb = 2 ** (b - 1) - 1
        pred = (1 - 1 / G) * phi / (12 * mb * mb)
        rel = float(err.mean() / pred.mean()) - 1
        check(f"error energy of the group quantizer against (19), b={b}", abs(rel) < 0.05, f"relative deviation {rel:+.4f}")
    phi_g = float((G * (v ** 2).amax(-1).sum(-1) / (x ** 2).sum(1)).mean())
    check("peak factor of Gaussian entries about 8.15", abs(phi_g - 8.15) < 0.1, f"{phi_g:.3f}")
    ok = all(Q.msg_bits2(d, b) == d * b + 16 * d // G for b in (2, 3, 4, 5, 6, 8)) and Q.msg_bits2(d, 16) == 16 * d
    check("message size l(b) = d b + 16 d / G, l(16) = 16 d (18)", ok)
    q, sc = DO.gq_codes(x[:64], 4)
    check("codes times scales equal the group quantizer bit for bit",
          torch.equal((q * sc).reshape(64, d), Q.gquant(x[:64], 4)))
    check("codes are integers within [-M_b, M_b]", torch.equal(q, q.round()) and float(q.abs().max()) <= 7)


# ------------------------------------------------------------------------------------------------ 2. rotation
def test_rotation():
    torch.manual_seed(1)
    for d in (2048, 1536):
        n = d & (-d)
        R = Q.hadamard(d).double()
        S = R * math.sqrt(n)
        check(f"Walsh-Hadamard entries are +-1/sqrt(n) up to float32 rounding, d={d}",
              bool(((S.abs() - 1).abs()[S != 0] < 1e-6).all()), "")
        S = torch.sign(S)
        e = float((S @ S.T / n - torch.eye(d, dtype=torch.float64)).abs().max())
        check(f"Walsh-Hadamard matrix orthonormal (exact signs), d={d}", e == 0.0, f"max |R R^T - I| = {e:.1e}")
        e = float((R @ R.T - torch.eye(d, dtype=torch.float64)).abs().max())
        check(f"Walsh-Hadamard matrix orthonormal in float32, d={d}", e < 1e-6, f"max |R R^T - I| = {e:.1e}")
        check(f"block size, d={d}", n == (2048 if d == 2048 else 512) and d // n == (1 if d == 2048 else 3))
        rot = DO.DetRot(d)
        x = torch.randn(32, d)
        xr = x @ Q.hadamard(d)
        q, sc = DO.gq_codes(xr, 4)
        qs = (q.reshape(32, d) * rot.s).reshape(32, rot.nb, rot.G, 128)
        I = qs @ rot.H128
        check(f"group sums are exact integers below 2^24, d={d}", torch.equal(I, I.round()) and float(I.abs().max()) < 2 ** 24)
        y = rot.inverse(q, sc)
        I64 = qs.double() @ rot.H128.double()
        check(f"integer group sums independent of the summation order, d={d}", torch.equal(I64.float(), I))
        ref = ((q * sc).reshape(32, d).double() @ Q.hadamard(d).double().T).float()
        e2 = float((y - ref).abs().max() / ref.abs().max())
        check(f"deterministic inverse equals the inverse rotation, d={d}", e2 < 1e-5, f"relative {e2:.1e}")
        y2 = rot.inverse(q.flip(0), sc.flip(0)).flip(0)
        check(f"deterministic inverse independent of the batch order, d={d}", torch.equal(y, y2))


# ------------------------------------------------------------------------------------------------ 3. predictor
def test_predictor():
    torch.manual_seed(2)
    d = 512
    W = torch.randn(d, d) / math.sqrt(d)
    c = torch.randn(d) * 0.1
    P = PR.Predictor(W, c)
    x = torch.randn(64, d).half()
    y = P(x)
    G = d // 128
    v = x.float().reshape(-1, G, 128)
    sx = (v.abs().amax(-1, keepdim=True) / 127.0).clamp(max=65504.0).half().float()
    q = torch.round(v / sx).clamp(-127, 127)
    perm = torch.randperm(128)
    P1 = torch.einsum("ngk,gkj->ngj", q, P.Wq)
    P2 = torch.einsum("ngk,gkj->ngj", q[:, :, perm], P.Wq[:, perm, :])
    P3 = (q.double().unsqueeze(-1) * P.Wq.double().unsqueeze(0)).sum(2).float()
    check("integer group sums independent of the summation order", torch.equal(P1, P2) and torch.equal(P1, P3))
    check("integer group sums below 2^24", float(P1.abs().max()) < 2 ** 24)
    yy = P(x.flip(0)).flip(0)
    check("integer prediction independent of the batch order", torch.equal(y, yy))
    P.chunk = 7
    check("integer prediction independent of the chunking", torch.equal(P(x), y))
    e = float(((y - P.float_pred(x)) ** 2).sum() / (P.float_pred(x) ** 2).sum())
    check("integer prediction close to the floating-point one", e < 1e-3, f"relative error energy {e:.1e}")


# ------------------------------------------------------------------------------------------------ 4. Proposition 1
class End:
    """One end of the mirrored split on a toy model: increments a_l = f_l(LN(x)), m_l = g_l(LN(x'))."""

    def __init__(self, x1):
        self.x = x1.clone()


def toy(L=6, d=256, b=3, eta_u=0.5, eta_d=1.0, erase=None, seed=3):
    torch.manual_seed(seed)
    A = [torch.randn(d, d, dtype=torch.float64) / math.sqrt(d) for _ in range(L)]
    M = [torch.randn(d, d, dtype=torch.float64) / math.sqrt(d) for _ in range(L)]
    pu = [PR.Predictor(0.5 * A[l].float(), torch.zeros(d)) for l in range(L)]
    pd = [PR.Predictor(0.5 * M[l].float(), torch.zeros(d)) for l in range(L)]
    ln = lambda v: v / v.pow(2).mean(-1, keepdim=True).sqrt()  # noqa: E731
    x1 = torch.randn(8, d, dtype=torch.float64)
    dev, edge = End(x1), End(x1)
    du = torch.zeros_like(x1)
    dd = torch.zeros_like(x1)
    hist = []
    for l in range(L):
        x_l = dev.x.clone()
        a = torch.tanh(ln(dev.x) @ A[l])                          # attention increment on the device
        abar_d = pu[l](ln(dev.x)).double()
        abar_e = pu[l](ln(edge.x)).double()
        s = a - abar_d + eta_u * du
        u = torch.zeros_like(s) if erase == ("up", l) else Q.gquant(s, b).double()
        du_new = s - u
        dev.x = dev.x + abar_d + u
        edge.x = edge.x + abar_e + u
        m = torch.tanh(ln(edge.x) @ M[l])                         # MoE increment at the edge server
        mbar_e = pd[l](ln(edge.x)).double()
        mbar_d = pd[l](ln(dev.x)).double()
        sd = m - mbar_e + eta_d * dd
        v = torch.zeros_like(sd) if erase == ("dn", l) else Q.gquant(sd, b).double()
        dd_new = sd - v
        dev.x = dev.x + mbar_d + v
        edge.x = edge.x + mbar_e + v
        hist.append(dict(x=x_l, a=a, m=m, nu=eta_u * du - du_new, nd=eta_d * dd - dd_new, du=du_new, dd=dd_new,
                         same=torch.equal(dev.x, edge.x)))
        du, dd = du_new, dd_new
    return hist, dev, edge


def test_prop1():
    hist, dev, edge = toy()
    check("Prop. 1(a): the two copies stay bit-identical", all(h["same"] for h in hist) and torch.equal(dev.x, edge.x))
    xs = [h["x"] for h in hist] + [dev.x]
    e = max(float((xs[l + 1] - (xs[l] + h["a"] + h["m"] + h["nu"] + h["nd"])).abs().max()) for l, h in enumerate(hist))
    check("Prop. 1(b): x_{l+1} = x_l + a_l + m_l + n^up_l + n^dn_l", e < 1e-9, f"max deviation {e:.1e}")
    for eta, key, nk in ((0.5, "du", "nu"), (1.0, "dd", "nd")):
        e = 0.0
        for l in range(len(hist)):
            lhs = sum(hist[j][nk] for j in range(l + 1))
            rhs = -hist[l][key] - (1 - eta) * sum((hist[j][key] for j in range(l)), torch.zeros_like(lhs))
            e = max(e, float((lhs - rhs).abs().max()))
        check(f"Prop. 1(c): summed noise of the sender with weight {eta}", e < 1e-9, f"max deviation {e:.1e}")
    hist, dev, edge = toy(eta_u=1.0, erase=("up", 2))
    check("Prop. 1(d): the copies stay identical with an erased uplink message", torch.equal(dev.x, edge.x))
    lhs = sum(hist[j]["nu"] for j in range(4))
    e = float((lhs + hist[3]["du"]).abs().max())
    check("Prop. 1(d): with weight 1 the lost innovation enters the next message", e < 1e-9, f"max deviation {e:.1e}")
    xs = [h["x"] for h in hist] + [dev.x]
    e = max(float((xs[l + 1] - (xs[l] + h["a"] + h["m"] + h["nu"] + h["nd"])).abs().max()) for l, h in enumerate(hist))
    check("Prop. 1(d): (b) holds with the erased message", e < 1e-9, f"max deviation {e:.1e}")


# ------------------------------------------------------------------------------------------------ 5. greedy vs DP
def test_greedy():
    rng = np.random.default_rng(4)
    worst, n = 0.0, 0
    for trial in range(20):
        tab = {}
        for k in range(5):
            c, beta = 10 ** rng.uniform(-4, -1), rng.uniform(0.6, 2.4)
            v = sorted((c * 2 ** (-beta * b) * rng.uniform(0.7, 1.3) for b in OC.BITS), reverse=True)
            tab[("up" if k % 2 else "dn", k)] = dict(zip(OC.BITS, v))
            tab[("up" if k % 2 else "dn", k)][16] = 0.0
        for cost, kl, _ in OC.greedy(tab, {k: 1.0 for k in tab}):
            opt = OC.dp_opt(tab, int(round(cost / 128)))
            worst = max(worst, (kl - opt) / max(opt, 1e-300) if opt > 0 else abs(kl))
            n += 1
    check("greedy on the convex hulls equals the dynamic-programming optimum at every visited point", worst <= 1e-8,
          f"{n} points, largest relative gap (rounding of the summed KL decrements) {worst:.1e}")
    h = OC.hull([(1, 5.0), (2, 4.9), (3, 1.0), (4, 0.9), (5, 0.1)])
    check("lower convex hull drops points above the chord", h == [(1, 5.0), (3, 1.0), (5, 0.1)], str(h))


def main():
    for t in (test_quantizer, test_rotation, test_predictor, test_prop1, test_greedy):
        t()
    n_ok = sum(ok for _, ok in RESULTS)
    print(f"TESTS PASS={n_ok} FAIL={len(RESULTS) - n_ok} total={len(RESULTS)}")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
