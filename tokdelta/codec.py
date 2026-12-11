# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Codecs of the baselines per-channel int and PCA + PQ, with the batched k-means and the per-stream fitting.

pca{d}pq{m}: the first d principal components are dealt round-robin to m sub-vectors (component i goes to sub-vector
i mod m), each coded by the index of the nearest of 256 codewords; 8 m bits per vector.
u<b>: per-channel uniform quantization with static mean, standard deviation and clip, D b bits per vector.
"""
import torch

from .common import cand_d


def split(z, m):
    """(n, d) -> (n, m, d / m) sub-vectors (component i goes to sub-vector i mod m)."""
    return z.reshape(z.shape[0], z.shape[1] // m, m).transpose(1, 2)


def merge(s):
    """(n, m, k) -> (n, m k), the inverse of split."""
    return s.transpose(1, 2).reshape(s.shape[0], -1)


@torch.no_grad()
def nearest(s, cb, budget=2 ** 27):
    """Indices (n, m) of the nearest centroids for sub-vectors s (n, m, k) and codebooks cb (m, 256, k)."""
    n, m, _ = s.shape
    c2 = cb.pow(2).sum(-1)[None]
    chunk = max(256, budget // (m * cb.shape[1]))
    out = [(c2 - 2 * torch.einsum("nmk,mck->nmc", t, cb)).argmin(-1) for t in s.split(chunk)]
    return torch.cat(out) if out else torch.zeros(0, m, dtype=torch.long, device=s.device)


@torch.no_grad()
def assign(x, c, budget=2 ** 27):
    """x (m, N, k) points of m independent sets, c (m, K, k) centroids -> (m, N) nearest-centroid indices."""
    m, N, _ = x.shape
    c2 = c.pow(2).sum(-1)[:, None, :]
    chunk = max(256, budget // (m * c.shape[1]))
    return torch.cat([(c2 - 2 * torch.bmm(x[:, i:i + chunk], c.transpose(1, 2))).argmin(-1)
                      for i in range(0, N, chunk)], 1)


@torch.no_grad()
def kmeans_sets(x, k=256, iters=25, seed0=0):
    """Lloyd's algorithm on m independent sets x (m, N, s) at once; set j uses a CPU generator seeded with seed0 + j for
    the initial centroids (random points) and for re-seeding empty clusters (random points). Returns (m, k, s) centroids."""
    m, N, s = x.shape
    assert N >= k, f"{N} points for {k} centroids"
    dev = x.device
    gens = [torch.Generator(device="cpu").manual_seed(seed0 + j) for j in range(m)]
    c = torch.stack([x[j, torch.randperm(N, generator=gens[j])[:k].to(dev)] for j in range(m)]).clone()
    off = (torch.arange(m, device=dev) * k)[:, None]
    flat_x = x.reshape(m * N, s)
    for _ in range(iters):
        a = assign(x, c)
        flat = (a + off).reshape(-1)
        sums = torch.zeros(m * k, s, device=dev).index_add_(0, flat, flat_x)
        cnt = torch.zeros(m * k, device=dev).index_add_(0, flat, torch.ones(flat.shape[0], device=dev))
        keep = cnt > 0
        cn = c.reshape(m * k, s).clone()
        cn[keep] = sums[keep] / cnt[keep, None]
        cn = cn.reshape(m, k, s)
        if not bool(keep.all()):
            empty = (~keep).reshape(m, k)
            for j in torch.nonzero(empty.any(1)).flatten().tolist():
                idx = torch.nonzero(empty[j]).flatten()
                r = torch.randperm(N, generator=gens[j])[:idx.numel()].to(dev)
                cn[j, idx] = x[j, r]
        c = cn
    return c


@torch.no_grad()
def pca_fit(x, chunk=32768, eig64=True):
    """Mean and principal components of x (N, D): sums in float64, eigendecomposition in float64 (eig64) or float32,
    eigenvalues descending. Returns mean (D,), eigval (D,), eigvec (D, D), all float32."""
    N, D = x.shape
    s1 = torch.zeros(D, dtype=torch.float64, device=x.device)
    s2 = torch.zeros(D, D, dtype=torch.float64, device=x.device)
    for i in range(0, N, chunk):
        t = x[i:i + chunk].double()
        s1 += t.sum(0)
        s2 += t.T @ t
    mean = s1 / N
    cov = s2 / N - torch.outer(mean, mean)
    ev, evec = torch.linalg.eigh(cov if eig64 else cov.float())
    return mean.float(), ev.flip(0).clamp(min=0).float(), evec.flip(1).float().contiguous()


@torch.no_grad()
def fit_stream(xtr, xho, rates, cap, eig64=True, seed0=0):
    """PCA of the training vectors, then per rate the candidates d of cand_d(rate, cap) with k-means codebooks on the
    training vectors; the candidate with the lowest held-out relative distortion (discarded components included) is
    kept. xtr (Ntr, D), xho (Nho, D) on the GPU in any float dtype.
    Returns dict(mean, eigval, eigvec, var_cum, n_train, n_held, rates={rate: dict(d, cb, dist={d: rel})})."""
    mean, ev, evec = pca_fit(xtr, eig64=eig64)
    ztr = (xtr.float() - mean) @ evec
    zho = (xho.float() - mean) @ evec
    tot = zho.pow(2).sum(1).mean()
    out = dict(mean=mean, eigval=ev, eigvec=evec, n_train=int(xtr.shape[0]), n_held=int(xho.shape[0]),
               var_cum=(ev.cumsum(0) / ev.sum().clamp(min=1e-30)), rates={})
    for r in rates:
        m = r // 8
        best, dist = None, {}
        for d in cand_d(r, cap):
            xs = split(ztr[:, :d], m).transpose(0, 1).contiguous()            # (m, Ntr, d/m)
            cb = kmeans_sets(xs, 256, 25, seed0)
            del xs
            hs = split(zho[:, :d], m)
            idx = nearest(hs, cb)
            rec = cb[torch.arange(m, device=cb.device)[None, :], idx]
            qerr = (hs - rec).pow(2).sum((1, 2)).mean()
            drop = zho[:, d:].pow(2).sum(1).mean()
            rel = float((qerr + drop) / tot)
            dist[d] = rel
            if best is None or rel < best[0]:
                best = (rel, d, cb)
        out["rates"][r] = dict(d=best[1], cb=best[2], dist=dist)
    return out


class PQ:
    """Encoder plus decoder of one stream at one rate. basis (D, d) in float32 or float16 (float16 bases are multiplied
    in float16), cb (m, 256, d / m) float32. __call__(x (n, D)) -> float32 reconstruction (n, D)."""

    def __init__(self, mean, basis, cb):
        self.mean = mean.float()
        self.basis = basis
        self.cb = cb.float()
        self.m = cb.shape[0]
        self.d = basis.shape[1]
        self.ar = torch.arange(self.m, device=cb.device)[None, :]

    @torch.no_grad()
    def __call__(self, x):
        xc = x.float() - self.mean
        if self.basis.dtype == torch.float16:
            z = (xc.half() @ self.basis).float()
        else:
            z = xc @ self.basis
        idx = nearest(split(z, self.m), self.cb)
        zh = merge(self.cb[self.ar, idx])
        if self.basis.dtype == torch.float16:
            return (zh.half() @ self.basis.T).float() + self.mean
        return zh @ self.basis.T + self.mean


# ------------------------------------------------------------------ per-channel uniform int-b ('u<b>')
class UQ:
    """Per channel: (x - mean) / std clipped to [-c, c], 2^bits evenly spaced levels including both ends,
    reconstruction scaled back. Scales are static (from calibration), so a vector costs D * bits. Returns float32."""

    def __init__(self, mean, std, c, bits):
        self.mean = mean.float()
        self.std = std.float().clamp(min=1e-6)
        self.c = float(c)
        self.bits = int(bits)
        self.lv = 2 ** self.bits - 1

    @torch.no_grad()
    def __call__(self, x):
        u = ((x.float() - self.mean) / self.std).clamp(-self.c, self.c)
        k = torch.round((u + self.c) / (2 * self.c) * self.lv)
        return (k / self.lv * 2 * self.c - self.c) * self.std + self.mean


@torch.no_grad()
def channel_stats(x, chunk=32768):
    """Per-channel mean and population standard deviation (float64 sums), returned as float32."""
    N, D = x.shape
    s1 = torch.zeros(D, dtype=torch.float64, device=x.device)
    s2 = torch.zeros(D, dtype=torch.float64, device=x.device)
    for i in range(0, N, chunk):
        t = x[i:i + chunk].double()
        s1 += t.sum(0)
        s2 += t.pow(2).sum(0)
    mean = s1 / N
    return mean.float(), (s2 / N - mean.pow(2)).clamp(min=0).sqrt().float()


@torch.no_grad()
def fit_uniform(xtr, xho, bits_list, c_grid, chunk=32768):
    """Per-channel statistics on the training vectors; for every bit width the clip c of c_grid with the lowest held-out
    relative distortion sum ||x - xh||^2 / sum ||x - mean||^2. Returns dict(mean, std, bits={b: dict(c, dist={c: rel})})."""
    mean, std = channel_stats(xtr, chunk)
    tot = sum(float((xho[i:i + chunk].float() - mean).pow(2).sum()) for i in range(0, xho.shape[0], chunk))
    out = dict(mean=mean, std=std, bits={})
    for b in bits_list:
        dist = {}
        for c in c_grid:
            q = UQ(mean, std, c, b)
            err = sum(float((xho[i:i + chunk].float() - q(xho[i:i + chunk])).pow(2).sum())
                      for i in range(0, xho.shape[0], chunk))
            dist[c] = err / max(tot, 1e-30)
        out["bits"][b] = dict(c=min(dist, key=dist.get), dist=dist)
    return out
