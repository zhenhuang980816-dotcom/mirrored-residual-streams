# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Quantizers of the hops.

G(b): group quantization with b bits per entry, group 128, fp16 scale max|v| / M_b per group, M_b = 2^(b-1) - 1 (eq. (17)).
H(b): Walsh-Hadamard rotation, then G(b), then the inverse rotation (eq. (20)). The matrix is
      R = blockdiag(H_n, ..., H_n) diag(s) / sqrt(n) with fixed seeded signs s on the rotated coordinates. Since G(b) is
      symmetric, G(y diag(s)) diag(s) = G(y) for every y, so the signs cancel in the reconstruction and H(b) equals the
      quantizer with the plain orthonormal Walsh-Hadamard matrix of the paper (tests/run_tests.py checks this).
Every quantizer can accumulate the squared error and the signal energy on the valid tokens (Acc), which the probes use.
Quant2 adds the deterministic inverse rotation at the receiver (detops) and the fp16 outliers of the baseline
"Memoryless, all components with fp16 outliers".
"""
import math

import torch

from . import detops as DO

GROUP = 128


def gquant(x, bits, group=GROUP):
    """Symmetric group-uniform quantization of x (n, D): per group a float16 scale max|v| / qmax (zero groups get scale
    1), values round(v / s) clipped to [-qmax, qmax]. Returns float32."""
    n, D = x.shape
    qmax = 2 ** (bits - 1) - 1
    v = x.float().reshape(n, D // group, group)
    s = (v.abs().amax(-1, keepdim=True) / qmax).clamp(max=65504.0).half().float()
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.round(v / s).clamp(-qmax, qmax)
    return (q * s).reshape(n, D)


def hadamard(d, seed=20261108, device="cpu"):
    """Orthonormal randomized Hadamard matrix R = blockdiag(H_n, ..., H_n) diag(s) / sqrt(n), with n the largest power
    of two dividing d (n = d = 2048 for OLMoE, three blocks of 512 for Granite's d = 1536), float32."""
    n = d & (-d)
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    B = torch.block_diag(*([H] * (d // n)))
    g = torch.Generator().manual_seed(seed)
    s = torch.randint(0, 2, (d,), generator=g).float() * 2 - 1
    return (B * s[None, :] / math.sqrt(n)).to(device)


class Acc:
    """Sums of squared quantization error and of signal energy on valid rows."""

    def __init__(self):
        self.err = 0.0
        self.sig = 0.0
        self.n = 0

    def add(self, x, xh, valid):
        if valid is not None:
            x, xh = x[valid], xh[valid]
        self.err += float((x.float() - xh.float()).pow(2).sum())
        self.sig += float(x.float().pow(2).sum())
        self.n += int(x.shape[0])

    def dump(self):
        return dict(err=self.err, sig=self.sig, n=self.n, mse=self.err / max(self.n, 1), rel=self.err / max(self.sig, 1e-30))


class Quant:
    """kind 'G' or 'H', bits b. __call__(x (n, D), valid=None) -> float32 reconstruction; accumulates into self.acc if set."""

    def __init__(self, kind, bits, R=None, group=GROUP):
        self.kind, self.bits, self.group = kind, int(bits), group
        self.R = R
        self.acc = None
        if kind == "H":
            assert R is not None

    @torch.no_grad()
    def __call__(self, x, valid=None):
        xf = x.float()
        if self.kind == "G":
            xh = gquant(xf, self.bits, self.group)
        else:
            xh = gquant(xf @ self.R, self.bits, self.group) @ self.R.T
        if self.acc is not None:
            self.acc.add(xf, xh, valid)
        return xh


def make(spec, R=None):
    """spec: None / 16 (exact) or 'G4', 'H3', ... -> Quant or None."""
    if spec is None or spec == 16 or spec == "16":
        return None
    spec = str(spec)
    return Quant(spec[0], int(spec[1:]), R=R)


# ----------------------------------------------------------------------------------------------- outliers, det mode
IDX_BITS = 11


def msg_bits2(d, bits, outlier=None, group=GROUP):
    """Bits of one message; outlier ('O', k): k entries in fp16 with an 11-bit index each."""
    if bits >= 16:
        return 16 * d
    b = d * bits + (d // group) * 16
    if outlier is not None:
        b += outlier[1] * (16 + IDX_BITS)
    return b


class Quant2:
    """kind 'G' or 'H', bits b.
    det=True: the sender rotates with the dense product, the receiver reconstructs with detops.DetRot (bit-exact).
    outlier ('O', k): per token the k entries of largest magnitude are sent in fp16 with their indices, the others are
    set to zero and quantized as above; the receiver writes the fp16 values over the reconstruction of the rest."""

    def __init__(self, kind, bits, R=None, rot=None, det=False, outlier=None):
        self.kind, self.bits = kind, int(bits)
        self.R, self.rot, self.det, self.outlier = R, rot, det, outlier
        self.acc = None
        if kind == "H":
            assert R is not None and (rot is not None or not det)

    def _base(self, xf):
        if self.kind == "G":
            return gquant(xf, self.bits)
        xr = xf @ self.R
        if not self.det:
            return gquant(xr, self.bits) @ self.R.T
        q, sc = DO.gq_codes(xr, self.bits)
        return self.rot.inverse(q, sc)

    @torch.no_grad()
    def __call__(self, x, valid=None):
        xf = x.float()
        if self.outlier is None:
            xh = self._base(xf)
        else:
            idx = xf.abs().topk(self.outlier[1], dim=-1).indices
            vals = xf.gather(1, idx).half().float()
            rest = xf.scatter(1, idx, 0.0)
            xh = self._base(rest).scatter(1, idx, vals)
        if self.acc is not None:
            self.acc.add(xf, xh, valid)
        return xh
