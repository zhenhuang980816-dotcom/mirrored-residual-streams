# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Calibration probes (no test question is touched).

    python -m tokdelta.probe --model olmoe --out RUNS/probe --work single:0:2/joint [--per-source 24]

Probe set: the first --per-source texts of each calibration source (validation and training splits, disjoint from the
test items). Reference: the uncoded forward; its log-probabilities at positions 0..n-2 of every sequence are kept in
float32 on the GPU. A probe runs one forward with some hops quantized and reports the source-equal mean of the
token-average KL(p_ref || p) (eq. (7)), the NLL of the next token, the top-1 agreement with the reference and, per
quantized hop, the squared quantization error on the valid tokens.

work single:i:n[:kinds]   single-hop divergences without prediction (scheme, mode G or H, layer, link, bits), share i
                          of n: the hop table
work psingle:i:n[:kinds]  single-hop divergences with prediction (modes PG, PH), share i of n
work joint[:kinds]        configurations with all hops coded, uniform and random bit widths, both splits
work pjoint[:kinds]       the same with prediction
work ef                   uniform configurations with error feedback (energy account of Table III)
work pefjoint             uniform configurations with prediction and error feedback (choice of the feedback weights)
work predfit              ridge fit of the predictors on the calibration texts outside the probe set, written to
                          ../pred/pred.pt
work pstats               energies and peak factors of the increments and innovations per layer (Fig. 4)
work xhw                  integer and floating-point predictors on the GPU against the CPU (Table III)
Several works are separated by /.
"""
import argparse
import os
import time

import numpy as np
import torch

from . import olmoe as M
from . import quant as Qz
from . import split as S
from .common import BITS, D, N_LAYERS, SOURCES, write_json
from .prepare import calib_sequences

CHUNK = 2048


def probe_set(tok, per_source):
    seqs = calib_sequences(tok, 0)
    cnt, out = {}, []
    for s in seqs:
        k = cnt.get(s[1], 0)
        if k < per_source:
            out.append(s)
            cnt[s[1]] = k + 1
    return out


class Probe:
    def __init__(self, model, seqs, dev):
        self.model, self.seqs, self.dev = model, seqs, dev
        self.bts = M.batches([len(s[0]) for s in seqs])
        self.pos = []
        for bt in self.bts:
            rows, cols, tg, sid = [], [], [], []
            for k, i in enumerate(bt):
                s = seqs[i][0]
                rows += [k] * (len(s) - 1)
                cols += list(range(len(s) - 1))
                tg += s[1:]
                sid += [seqs[i][1]] * (len(s) - 1)
            self.pos.append((torch.tensor(rows, device=dev), torch.tensor(cols, device=dev),
                             torch.tensor(tg, device=dev), torch.tensor(sid, device=dev)))
        self.ref = None
        self.n_pos = sum(int(p[0].numel()) for p in self.pos)

    @torch.no_grad()
    def _lp(self, h, rows, cols):
        return torch.log_softmax(self.model.lm_head(h[rows, cols]).float(), -1)

    @torch.no_grad()
    def run(self, state, keep_ref=False):
        """Returns dict(kl, nll, agree, per_source=...) for the Split state (None = original forward)."""
        S.set_split(self.model, state)
        nsrc = len(SOURCES)
        kl, nll, agr, cnt = (np.zeros(nsrc) for _ in range(4))
        refs = []
        try:
            for bi, bt in enumerate(self.bts):
                ids, att = M.pad_right([self.seqs[i][0] for i in bt], self.dev)
                h = M.hidden_last(self.model, ids, att)
                rows, cols, tg, sid = self.pos[bi]
                for j in range(0, rows.numel(), CHUNK):
                    r, c, t, si = rows[j:j + CHUNK], cols[j:j + CHUNK], tg[j:j + CHUNK], sid[j:j + CHUNK]
                    lp = self._lp(h, r, c)
                    if keep_ref:
                        refs.append(lp)
                        lr = lp
                    else:
                        lr = self.ref[bi][j // CHUNK]
                    k = (lr.exp() * (lr - lp)).sum(-1).double()
                    n = -lp.gather(1, t[:, None])[:, 0].double()
                    g = (lp.argmax(-1) == lr.argmax(-1)).double()
                    sic = si.cpu().numpy()
                    np.add.at(kl, sic, k.cpu().numpy())
                    np.add.at(nll, sic, n.cpu().numpy())
                    np.add.at(agr, sic, g.cpu().numpy())
                    np.add.at(cnt, sic, 1)
                if keep_ref:
                    nb = (rows.numel() + CHUNK - 1) // CHUNK
                    self.ref = (self.ref or []) + [refs[-nb:]]
        finally:
            S.set_split(self.model, None)
        c = np.maximum(cnt, 1)
        return dict(kl=float(np.mean(kl / c)), nll=float(np.mean(nll / c)), agree=float(np.mean(agr / c)),
                    per_source=dict(kl=(kl / c).tolist(), nll=(nll / c).tolist(), agree=(agr / c).tolist(),
                                    n=cnt.tolist()))


def make_state(scheme, kind, R, bu=None, bd=None, acc=False, ef_u=0.0, ef_d=0.0):
    """bu, bd: lists over layers of bit widths (None = exact)."""
    def mk(b):
        if b is None:
            return None
        q = Qz.Quant(kind, b, R=R if kind == "H" else None)
        if acc:
            q.acc = Qz.Acc()
        return q
    qu = [mk(b) for b in bu] if bu is not None else None
    qd = [mk(b) for b in bd] if bd is not None else None
    return S.Split(scheme, qu=qu, qd=qd, ef_u=ef_u, ef_d=ef_d), qu, qd


def single_work(kinds=("G", "H")):
    items = []
    for kind in kinds:
        for scheme in ("mirror", "memoryless"):
            for l in range(N_LAYERS):
                dirs = ("up", "dn") if scheme == "mirror" else ("up",)
                for dr in dirs:
                    for b in BITS:
                        items.append((scheme, kind, l, dr, b))
    return items


def joint_work(seed=20261108, n_rand=12, kinds=("G", "H")):
    rng = np.random.default_rng(seed)
    items = []
    for scheme in ("mirror", "memoryless"):
        for kind in kinds:
            for b in (3, 4, 5, 6, 8):
                items.append((scheme, kind, f"uni{b}", [b] * N_LAYERS, [b] * N_LAYERS))
            for bu, bd in ((3, 8), (4, 8), (3, 5), (4, 5), (2, 8), (5, 4), (8, 4), (8, 3)):
                items.append((scheme, kind, f"u{bu}d{bd}", [bu] * N_LAYERS, [bd] * N_LAYERS))
        for r in range(n_rand):
            bu = rng.choice([3, 4, 5, 6], N_LAYERS).tolist()
            bd = rng.choice([3, 4, 5, 6], N_LAYERS).tolist()
            items.append((scheme, kinds[0], f"rand{r}", bu, bd))
    return items


def ef_work():
    """Error-feedback configurations (scheme, kind, name, bu, bd, ef_u, ef_d); the same uniform bits without feedback
    are in joint_work."""
    items = []
    for kind in ("G", "H"):
        for bu, bd in ((3, 3), (4, 4), (5, 5), (3, 8), (4, 8), (2, 8), (8, 3), (8, 4), (3, 4), (3, 5)):
            for efu, efd in ((1.0, 1.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.5)):
                if bu >= 8 and efu:
                    continue
                if bd >= 8 and efd:
                    continue
                items.append(("mirror", kind, f"u{bu}d{bd}-ef{efu:g}-{efd:g}", [bu] * N_LAYERS, [bd] * N_LAYERS,
                              efu, efd))
        for bu, bd in ((4, 4), (8, 3), (8, 4), (4, 5), (5, 5)):
            for efd in (1.0, 0.5):
                items.append(("memoryless", kind, f"u{bu}d{bd}-ef0-{efd:g}", [bu] * N_LAYERS, [bd] * N_LAYERS,
                              0.0, efd))
    return items


@torch.no_grad()
def pstats_work(model, seqs, dev, R, pu, pd):
    """Per layer on the probe set (clean forward): energies of x', a, m and of the innovations a - P_u(h) and
    m - P_d(z) under the fixed-point predictors, and the group peak factors (sum of 128 x squared group maxima over the
    energy) of a, m and the two innovations, without and with the Hadamard rotation."""
    keys = ("xp", "a", "m", "ia", "im")
    acc = [{k: dict(e=0.0, pk=0.0, pkH=0.0) for k in keys} for _ in range(N_LAYERS)]
    cnt = [0] * N_LAYERS
    fx = [dict(du=0.0, nu=0.0, dd=0.0, nd=0.0) for _ in range(N_LAYERS)]
    tok = [dict(a=[], m=[], me=[]) for _ in range(N_LAYERS)]        # per-token innovation-to-increment energy ratios

    def peak(t):
        v = t.float().reshape(t.shape[0], D // Qz.GROUP, Qz.GROUP)
        return float((v.abs().amax(-1).pow(2) * Qz.GROUP).sum())

    st = S.Split("mirror")
    sample = {}

    def gmax(v):
        return v.float().reshape(D // Qz.GROUP, Qz.GROUP).abs().amax(-1).tolist()

    def cap(l, h, a, z, m):
        xp = st.last_xp
        ph, pz = pu[l](h), pd[l](z)
        if l in (1, 8) and f"L{l}" not in sample and h.shape[0] > 40:
            j = 37                                                     # one token in the middle of the first batch
            ia_j = a[j].float() - ph[j]
            im_j = m[j].float() - pz[j]
            sample[f"L{l}"] = dict(token=j, a=gmax(a[j]), ia=gmax(ia_j), m=gmax(m[j]), im=gmax(im_j),
                                   imH=gmax(im_j[None] @ R), mH=gmax(m[j].float()[None] @ R),
                                   rms=dict(a=float(a[j].float().pow(2).mean().sqrt()),
                                            ia=float(ia_j.pow(2).mean().sqrt()),
                                            m=float(m[j].float().pow(2).mean().sqrt()),
                                            im=float(im_j.pow(2).mean().sqrt()),
                                            xp=float(xp[j].float().pow(2).mean().sqrt())))
        fh, fz = pu[l].float_pred(h), pd[l].float_pred(z)
        fx[l]["du"] += float((ph - fh).pow(2).sum())
        fx[l]["nu"] += float(fh.pow(2).sum())
        fx[l]["dd"] += float((pz - fz).pow(2).sum())
        fx[l]["nd"] += float(fz.pow(2).sum())
        ia = a.float() - ph
        im = m.float() - pz
        tok[l]["a"].append((ia.pow(2).sum(1) / a.float().pow(2).sum(1).clamp(min=1e-30)).cpu())
        tok[l]["m"].append((im.pow(2).sum(1) / m.float().pow(2).sum(1).clamp(min=1e-30)).cpu())
        tok[l]["me"].append(m.float().pow(2).sum(1).cpu())
        for k, t in (("xp", xp), ("a", a), ("m", m), ("ia", ia), ("im", im)):
            s_ = acc[l][k]
            s_["e"] += float(t.float().pow(2).sum())
            if k != "xp":
                s_["pk"] += peak(t)
                s_["pkH"] += peak(t.float() @ R)
        cnt[l] += int(h.shape[0])

    st.capture = cap
    S.set_split(model, st)
    try:
        for bt in M.batches([len(s[0]) for s in seqs]):
            ids, att = M.pad_right([seqs[i][0] for i in bt], dev)
            M.hidden_last(model, ids, att)
    finally:
        S.set_split(model, None)
    out = []
    for l in range(N_LAYERS):
        n = max(cnt[l], 1)
        row = dict(n=cnt[l])
        for k in keys:
            row[f"{k}_energy"] = acc[l][k]["e"] / n
            if k != "xp":
                row[f"{k}_peak"] = acc[l][k]["pk"] / max(acc[l][k]["e"], 1e-30)
                row[f"{k}_peakH"] = acc[l][k]["pkH"] / max(acc[l][k]["e"], 1e-30)
        row["a_over_xp"] = row["a_energy"] / max(row["xp_energy"], 1e-30)
        row["ia_over_a"] = row["ia_energy"] / max(row["a_energy"], 1e-30)
        row["im_over_m"] = row["im_energy"] / max(row["m_energy"], 1e-30)
        row["fixed_vs_float_up"] = fx[l]["du"] / max(fx[l]["nu"], 1e-30)
        row["fixed_vs_float_dn"] = fx[l]["dd"] / max(fx[l]["nd"], 1e-30)
        ra, rm, me = torch.cat(tok[l]["a"]), torch.cat(tok[l]["m"]), torch.cat(tok[l]["me"])
        top = me >= torch.quantile(me, 0.99)                                # the 1% tokens with the largest MoE increment
        row["tok"] = dict(ia_over_a_median=float(ra.median()), ia_over_a_p90=float(torch.quantile(ra, 0.9)),
                          ia_over_a_frac_gt1=float((ra > 1).float().mean()),
                          im_over_m_median=float(rm.median()), im_over_m_p90=float(torch.quantile(rm, 0.9)),
                          im_over_m_frac_gt1=float((rm > 1).float().mean()),
                          m_energy_share_top1=float(me[top].sum() / me.sum().clamp(min=1e-30)),
                          im_over_m_median_rest=float(rm[~top].median()))
        out.append(row)
    return dict(layers=out, sample=sample)


@torch.no_grad()
def xhw_work(model, seqs, dev, pu, pd, n_max=4096):
    """Cross-hardware check of the predictors: the predictor inputs h = LN1(x) and z = LN2(x') of the first n_max token
    positions of the probe set (clean forward) are fed to every predictor on the GPU and on the CPU, once with the
    fixed-point evaluation of pred.py and once in floating point (x @ W + c, float32); per layer the number of output
    entries that differ between the two devices and the largest relative difference."""
    from . import predictor as PR
    torch.set_num_threads(4)
    st = S.Split("mirror")
    keep = [dict(h=[], z=[], n=0) for _ in range(N_LAYERS)]

    def cap(l, h, a, z, m):
        k = keep[l]
        if k["n"] < n_max:
            t = min(n_max - k["n"], h.shape[0])
            k["h"].append(h[:t].detach().clone())
            k["z"].append(z[:t].detach().clone())
            k["n"] += t

    st.capture = cap
    S.set_split(model, st)
    try:
        for bt in M.batches([len(s[0]) for s in seqs]):
            if min(k["n"] for k in keep) >= n_max:
                break
            ids, att = M.pad_right([seqs[i][0] for i in bt], dev)
            M.hidden_last(model, ids, att)
    finally:
        S.set_split(model, None)

    def to_cpu(p):
        q = PR.Predictor.__new__(PR.Predictor)
        q.D, q.chunk = p.D, p.chunk
        q.sw, q.Wq, q.c, q.Wf = p.sw.cpu(), p.Wq.cpu(), p.c.cpu(), p.Wf.cpu()
        return q

    rows, tot = [], dict(n=0, fixed_diff=0, float_diff=0, entries=0)
    for l in range(N_LAYERS):
        row = dict(layer=l, n=keep[l]["n"])
        for name, P, X in (("up", pu[l], torch.cat(keep[l]["h"])), ("dn", pd[l], torch.cat(keep[l]["z"]))):
            Pc = to_cpu(P)
            g_fix, c_fix = P(X).cpu(), Pc(X.cpu())
            g_flt, c_flt = P.float_pred(X).cpu(), Pc.float_pred(X.cpu())
            nfix = int((g_fix != c_fix).sum())
            nflt = int((g_flt != c_flt).sum())
            rel = float(((g_flt - c_flt).abs().max() / g_flt.abs().max().clamp(min=1e-30)))
            row[name] = dict(fixed_diff=nfix, float_diff=nflt, float_maxrel=rel, entries=int(g_fix.numel()))
            tot["fixed_diff"] += nfix
            tot["float_diff"] += nflt
            tot["entries"] += int(g_fix.numel())
        rows.append(row)
        print(f"xhw layer {l}: {row}", flush=True)
    tot["n"] = min(k["n"] for k in keep)
    import platform
    return dict(layers=rows, total=tot, gpu=torch.cuda.get_device_name(0), cpu=platform.processor() or platform.machine())


@torch.no_grad()
def ridge_work(model, tok, dev, lam_grid=(1e-3, 1e-2, 1e-1, 1.0), exclude=0, save=None):
    """Ridge predictors a ~ [LN1(x), 1] and m ~ [z, 1] per layer: sums on the 80% training items, solve, then the
    held-out relative residual energy for each lambda (relative to the held-out energy of the target).
    exclude: the first `exclude` items of every source (the probe set) are left out of both parts.
    save: path; the W and c of the lambda with the lowest held-out error are saved per layer."""
    seqs = calib_sequences(tok, 0)
    if exclude:
        cnt, keep = {}, []
        for s in seqs:
            k = cnt.get(s[1], 0)
            cnt[s[1]] = k + 1
            if k >= exclude:
                keep.append(s)
        seqs = keep
    tr = [s for s in seqs if not s[2]]
    ho = [s for s in seqs if s[2]]
    P = {k: [dict(XX=torch.zeros(D + 1, D + 1, dtype=torch.float64, device=dev),
                  XY=torch.zeros(D + 1, D, dtype=torch.float64, device=dev)) for _ in range(N_LAYERS)]
         for k in ("a", "m")}

    def aug(t):
        t = t.double()
        return torch.cat([t, torch.ones(t.shape[0], 1, dtype=t.dtype, device=t.device)], 1)

    def cap_tr(l, h, a, z, m):
        for k, X, Y in (("a", h, a), ("m", z, m)):
            Xa = aug(X)
            P[k][l]["XX"] += Xa.T @ Xa
            P[k][l]["XY"] += Xa.T @ Y.double()

    def run(sq, cap):
        st = S.Split("mirror", capture=cap)
        S.set_split(model, st)
        try:
            for bt in M.batches([len(s[0]) for s in sq]):
                ids, att = M.pad_right([sq[i][0] for i in bt], dev)
                M.hidden_last(model, ids, att)
        finally:
            S.set_split(model, None)

    run(tr, cap_tr)
    W = {k: [] for k in P}
    for k in list(P):
        for l in range(N_LAYERS):
            XX, XY = P[k][l]["XX"], P[k][l]["XY"]
            sc = float(torch.diagonal(XX)[:D].mean())
            ws = {}
            for lam in lam_grid:
                A = XX + lam * sc * torch.eye(D + 1, dtype=XX.dtype, device=dev)
                A[D, D] = XX[D, D]
                ws[lam] = torch.linalg.solve(A, XY).float()
            W[k].append(ws)
        del P[k]
    res = {k: [dict(err={str(lam): 0.0 for lam in lam_grid}, energy=0.0, sq=0.0, n=0, sum=None)
               for _ in range(N_LAYERS)] for k in W}

    def cap_ho(l, h, a, z, m):
        for k, X, Y in (("a", h, a), ("m", z, m)):
            Xa = torch.cat([X.float(), torch.ones(X.shape[0], 1, device=X.device)], 1)
            Yf = Y.float()
            r = res[k][l]
            for lam, w in W[k][l].items():
                r["err"][str(lam)] += float((Yf - Xa @ w).pow(2).sum())
            r["energy"] += float(Yf.pow(2).sum())
            s = Yf.sum(0).double()
            r["sum"] = s if r["sum"] is None else r["sum"] + s
            r["sq"] += float(Yf.double().pow(2).sum())
            r["n"] += int(Yf.shape[0])

    run(ho, cap_ho)
    out = {}
    best = {}
    for k in res:
        rows = []
        best[k] = []
        for l, r in enumerate(res[k]):
            n = max(r["n"], 1)
            cen = r["sq"] - float((r["sum"].pow(2)).sum()) / n
            rel = {lam: e / max(r["energy"], 1e-30) for lam, e in r["err"].items()}
            lb = min(rel, key=rel.get)
            best[k].append(float(lb))
            rows.append(dict(n=r["n"], energy=r["energy"] / n, centered_var=cen / n, rel_err=rel, best_lambda=lb,
                             rel_err_centered={lam: e / max(cen, 1e-30) for lam, e in r["err"].items()}))
        out[k] = rows
    out["n_train_seqs"], out["n_held_seqs"], out["exclude"] = len(tr), len(ho), exclude
    if save:
        z = {}
        for k, tag in (("a", "u"), ("m", "d")):
            Ws, cs = [], []
            for l in range(N_LAYERS):
                w = W[k][l][float(best[k][l])] if float(best[k][l]) in W[k][l] else W[k][l][best[k][l]]
                Ws.append(w[:D].cpu().contiguous())
                cs.append(w[D].cpu().contiguous())
            z[f"W{tag}"], z[f"c{tag}"] = Ws, cs
        z["lambda"] = best
        torch.save(z, save)
    return out



def psingle_work(kinds=("G", "H")):
    items = []
    for kind in kinds:
        for l in range(N_LAYERS):
            for dr in ("up", "dn"):
                for b in BITS:
                    items.append(("mirror", kind, l, dr, b))
    return items


def pjoint_work(kinds=("G", "H")):
    items = []
    for kind in kinds:
        for bu, bd in ((2, 3), (2, 4), (3, 3), (3, 4), (4, 4), (3, 5), (4, 5), (5, 5), (3, 6), (4, 6)):
            items.append(("mirror", kind, f"p-u{bu}d{bd}", [bu] * N_LAYERS, [bd] * N_LAYERS, True, True))
            items.append(("mirror", kind, f"pdn-u{bu}d{bd}", [bu] * N_LAYERS, [bd] * N_LAYERS, False, True))
        for bu, bd in ((4, 4), (4, 5), (5, 5), (3, 5), (4, 6)):
            items.append(("memoryless", kind, f"pdn-u{bu}d{bd}", [bu] * N_LAYERS, [bd] * N_LAYERS, False, True))
    return items


def pefjoint_work(kind="H"):
    """Prediction plus error feedback (scheme, kind, name, bu, bd, pred_u, pred_d, ef_u, ef_d), for choosing the
    feedback weights on the calibration texts."""
    items = []
    for bu, bd in ((3, 3), (3, 4), (4, 4), (2, 4), (4, 5)):
        for eu, ed in ((0.0, 0.0), (1.0, 1.0), (0.5, 0.5), (1.0, 0.5), (0.5, 1.0)):
            items.append(("mirror", kind, f"p-u{bu}d{bd}-ef{eu:g}-{ed:g}", [bu] * N_LAYERS, [bd] * N_LAYERS,
                          True, True, eu, ed))
    for bu, bd in ((4, 4), (4, 5)):
        for ed in (0.0, 0.5, 1.0):
            items.append(("memoryless", kind, f"pdn-u{bu}d{bd}-ef0-{ed:g}", [bu] * N_LAYERS, [bd] * N_LAYERS,
                          False, True, 0.0, ed))
    return items


def run_task(task, a, model, tok, dev, R, seqs, pr, head):
    work = task.split(":")
    kinds = tuple(work[3]) if work[0] in ("single", "psingle") and len(work) > 3 else (
        tuple(work[1]) if work[0] in ("joint", "pjoint") and len(work) > 1 else ("G", "H"))
    if work[0] == "predfit":
        os.makedirs(os.path.join(a.out, "..", "pred"), exist_ok=True)
        path = os.path.join(a.out, "..", "pred", "pred.pt")
        res = ridge_work(model, tok, dev, exclude=a.per_source, save=path)
        write_json(os.path.join(a.out, "predfit.json"), res)
        return
    if work[0] == "pefjoint":
        from . import predictor as PR
        pu, pd = PR.load(os.path.join(a.out, "..", "pred", "pred.pt"), dev)
        rows = []
        path = os.path.join(a.out, "pefjoint.json")
        for k, (scheme, kind, name, bu, bd, upu, upd, eu, ed) in enumerate(pefjoint_work(kinds[0] if kinds != ("G", "H") else "H")):
            st, qu, qd = make_state(scheme, kind, R, bu, bd, acc=True, ef_u=eu, ef_d=ed)
            st.pu = pu if upu else None
            st.pd = pd if upd else None
            t2 = time.time()
            r = pr.run(st)
            r.update(scheme=scheme, kind=kind, name=name, bu=bu, bd=bd, pred_u=upu, pred_d=upd, ef_u=eu, ef_d=ed,
                     sec=time.time() - t2)
            rows.append(r)
            head["rows"] = rows
            write_json(path, head)
            print(f"[{k + 1}] {scheme} {kind} {name}: KL {r['kl']:.3e} ({r['sec']:.1f} s)", flush=True)
        return
    if work[0] in ("psingle", "pjoint"):
        from . import predictor as PR
        pu, pd = PR.load(os.path.join(a.out, "..", "pred", "pred.pt"), dev)
        rows = []
        if work[0] == "psingle":
            i, n = int(work[1]), int(work[2])
            items = psingle_work(kinds)[i::n]
            path = os.path.join(a.out, f"psingle_{i}of{n}.json")
        else:
            items = pjoint_work(kinds)
            path = os.path.join(a.out, "pjoint.json")
        for k, it in enumerate(items):
            if work[0] == "psingle":
                scheme, kind, l, dr, b = it
                bu = [None] * N_LAYERS
                bd = [None] * N_LAYERS
                (bu if dr == "up" else bd)[l] = b
                usep_u, usep_d, name = dr == "up", dr == "dn", f"L{l}{dr}b{b}"
            else:
                scheme, kind, name, bu, bd, usep_u, usep_d = it
            st, qu, qd = make_state(scheme, kind, R, bu, bd, acc=True)
            st.pu = pu if usep_u else None
            st.pd = pd if usep_d else None
            t2 = time.time()
            r = pr.run(st)
            r.update(scheme=scheme, kind=kind, name=name, bu=bu, bd=bd, pred_u=usep_u, pred_d=usep_d,
                     sec=time.time() - t2)
            if work[0] == "psingle":
                q = (qu if dr == "up" else qd)[l]
                r.update(layer=l, dir=dr, bits=b, dist=q.acc.dump())
            else:
                r.update(dist_up=[q.acc.dump() if q is not None else None for q in qu],
                         dist_dn=[q.acc.dump() if q is not None else None for q in qd])
            rows.append(r)
            if k % 8 == 0 or k == len(items) - 1:
                head["rows"] = rows
                write_json(path, head)
                print(f"[{k + 1}/{len(items)}] {scheme} {kind} {name}: KL {r['kl']:.3e} ({r['sec']:.1f} s)", flush=True)
        head["rows"] = rows
        write_json(path, head)
        return
    if work[0] == "pstats":
        from . import predictor as PR
        pu, pd = PR.load(os.path.join(a.out, "..", "pred", "pred.pt"), dev)
        head["pstats"] = pstats_work(model, seqs, dev, R, pu, pd)
        write_json(os.path.join(a.out, "pstats.json"), head)
        return
    if work[0] == "xhw":
        from . import predictor as PR
        pu, pd = PR.load(os.path.join(a.out, "..", "pred", "pred.pt"), dev)
        head["xhw"] = xhw_work(model, seqs, dev, pu, pd)
        write_json(os.path.join(a.out, "xhw.json"), head)
        return
    if work[0] == "single":
        i, n = int(work[1]), int(work[2])
        items = single_work(kinds)
        mine = items[i::n]
        path = os.path.join(a.out, f"single_{i}of{n}.json")
        rows = []
        for k, (scheme, kind, l, dr, b) in enumerate(mine):
            bu = [None] * N_LAYERS
            bd = [None] * N_LAYERS
            (bu if dr == "up" else bd)[l] = b
            st, qu, qd = make_state(scheme, kind, R, bu, bd, acc=True)
            t2 = time.time()
            r = pr.run(st)
            q = (qu if dr == "up" else qd)[l]
            r.update(scheme=scheme, kind=kind, layer=l, dir=dr, bits=b, dist=q.acc.dump(), sec=time.time() - t2)
            rows.append(r)
            if k % 8 == 0 or k == len(mine) - 1:
                head["rows"] = rows
                write_json(path, head)
                print(f"[{k + 1}/{len(mine)}] {scheme} {kind} L{l} {dr} b{b}: KL {r['kl']:.3e} rel {r['dist']['rel']:.3e} "
                      f"({r['sec']:.1f} s)", flush=True)
        head["rows"] = rows
        write_json(path, head)
        return
    if work[0] in ("joint", "ef"):
        rows = []
        path = os.path.join(a.out, f"{work[0]}.json")
        lst = joint_work(kinds=kinds) if work[0] == "joint" else ef_work()
        for k, it in enumerate(lst):
            scheme, kind, name, bu, bd = it[:5]
            efu, efd = (it[5], it[6]) if len(it) > 5 else (0.0, 0.0)
            st, qu, qd = make_state(scheme, kind, R, bu, bd, acc=True, ef_u=efu, ef_d=efd)
            t2 = time.time()
            r = pr.run(st)
            r.update(scheme=scheme, kind=kind, name=name, bu=bu, bd=bd, ef_u=efu, ef_d=efd,
                     dist_up=[q.acc.dump() if q is not None else None for q in qu],
                     dist_dn=[q.acc.dump() if q is not None else None for q in qd], sec=time.time() - t2)
            rows.append(r)
            head["rows"] = rows
            write_json(path, head)
            print(f"[{k + 1}] {scheme} {kind} {name}: KL {r['kl']:.3e} agree {r['agree']:.4f} ({r['sec']:.1f} s)",
                  flush=True)
        return
    raise ValueError(task)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--per-source", type=int, default=24)
    p.add_argument("--model", default="olmoe")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    tok, model, info = S.load(a.model)
    global D, N_LAYERS
    D, N_LAYERS = info.d, info.n_layers
    dev = model.model.embed_tokens.weight.device
    R = Qz.hadamard(D, device=dev)
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)
    seqs = probe_set(tok, a.per_source)
    pr = Probe(model, seqs, dev)
    t1 = time.time()
    base = pr.run(None, keep_ref=True)
    same = pr.run(S.Split("mirror"))
    same_m = pr.run(S.Split("memoryless"))
    print(f"probe set: {len(seqs)} sequences, {pr.n_pos} positions; ref NLL {base['nll']:.4f}; identity mirror KL "
          f"{same['kl']:.2e} agree {same['agree']:.4f}, memoryless KL {same_m['kl']:.2e} ({time.time() - t1:.0f} s)",
          flush=True)
    head0 = dict(n_seqs=len(seqs), n_pos=pr.n_pos, per_source=a.per_source, ref=base, identity_mirror=same,
                 identity_memoryless=same_m)
    for task in a.work.split("/"):
        run_task(task, a, model, tok, dev, R, seqs, pr, dict(head0))
        with open(os.path.join(a.out, task.replace(":", "_") + ".done"), "w") as fh:
            fh.write(f"{time.time() - t0:.0f}\n")
        print(f"TASK_DONE {task} {time.time() - t0:.0f} s", flush=True)
    print(f"PROBE_DONE {a.work} {time.time() - t0:.0f} s, max GPU memory "
          f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
