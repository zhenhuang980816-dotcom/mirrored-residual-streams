# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Deterministic operators for the two ends of TokDelta.

Both ends must obtain the same copy of the residual stream bit for bit. Besides the predictors (predictor.py, integer
arithmetic), the operations that both ends evaluate on their own copy are
  - the RMSNorms that form the predictor inputs and the expert input (LN1 and LN2 of every layer), and
  - the dequantization and the inverse rotation of every received message.
This module implements them so that every floating-point operation is a single IEEE-754 operation (add, multiply,
divide, square root, all correctly rounded) in an order that does not depend on the hardware or on the batch:
  - det_rmsnorm: squares of fp16 inputs are exact in fp32; they are summed by pairwise addition in a fixed tree;
    mean = sum / d, r = 1 / sqrt(mean + eps) in float64 rounded once to float32, y = fp16(x r), out = w * y (fp16).
  - DetRot.inverse: the rotation of quant.py is R = blockdiag(H_n) diag(s) / sqrt(n) (Sylvester H_n, n = 2048 for
    OLMoE, three blocks of 512 for Granite). The reconstruction is y = ((q * sc) * s) @ blockdiag(H_n) / sqrt(n) with
    integer codes q and fp16 group scales sc (group 128). Since H_n = H_{n/128} (x) H_128, every output entry is
    sum_g H[g, .] sc_g I_g with I_g = sum_k (q s)_{g,k} H_128[k, .] an exact integer (|I_g| <= 128 * 127 < 2^24, so the
    fp32 product is exact for any summation order), then sc_g * I_g (one rounding), then a fixed-order butterfly over
    the n/128 groups, then a multiplication by the fp32 constant 1 / sqrt(n).
The forward rotation is evaluated by the sender alone and need not be deterministic.
"""
import math

import torch

GROUP = 128


# ----------------------------------------------------------------------------------------------- normalization
def _inv32(c):
    """float32(1 / float32(c)) as a Python float: the constant CUDA uses for a division by the scalar c."""
    return float(torch.tensor(1.0, dtype=torch.float32) / torch.tensor(c, dtype=torch.float32))


def pairwise_sum_last(v):
    """Sum over the last dimension by pairwise addition in a fixed tree (independent of the hardware)."""
    while v.shape[-1] > 1:
        n = v.shape[-1]
        if n % 2:
            head = v[..., : n - 1]
            v = torch.cat([head[..., 0::2] + head[..., 1::2], v[..., n - 1:]], -1)
        else:
            v = v[..., 0::2] + v[..., 1::2]
    return v


def det_rmsnorm(norm, x):
    """Deterministic version of the RMSNorm module `norm` (OLMoE / Granite: weight * fp16(x * rsqrt(mean(x^2) + eps))).
    The square root and the reciprocal are taken in float64 (IEEE on both the CPU and the GPU, unaffected by
    single-precision fast-math paths) and rounded once to float32."""
    eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
    dt = x.dtype
    xf = x.float()
    s = pairwise_sum_last(xf * xf)
    var = s * _inv32(float(x.shape[-1])) + _f32(eps)
    r = (1.0 / torch.sqrt(var.double())).float()
    y = (xf * r).to(dt)
    return norm.weight * y


def _f32(c):
    return float(torch.tensor(c, dtype=torch.float32))


# ----------------------------------------------------------------------------------------------- quantization
def gq_codes(x, bits, group=GROUP):
    """Codes and scales of quant.gquant: x (n, D) -> q (n, D/group, group) float32 integers, sc (n, D/group, 1) fp32
    values of fp16 scales. q * sc equals quant.gquant(x, bits) bit for bit."""
    n, D = x.shape
    qmax = 2 ** (bits - 1) - 1
    v = x.float().reshape(n, D // group, group)
    s = (v.abs().amax(-1, keepdim=True) / qmax).clamp(max=65504.0).half().float()
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.round(v / s).clamp(-qmax, qmax)
    return q, s


def sylvester(n, device="cpu"):
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H.to(device)


def rot_signs(d, seed=20261108, device="cpu"):
    """The sign vector s of quant.hadamard (same generator calls)."""
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 2, (d,), generator=g).float() * 2 - 1).to(device)


class DetRot:
    """Deterministic reconstruction for one hidden size d (and the sender-side forward rotation in Kronecker form)."""

    def __init__(self, d, seed=20261108, device="cpu"):
        self.d = d
        self.n = d & (-d)
        self.nb = d // self.n
        self.G = self.n // GROUP
        self.s = rot_signs(d, seed, device)
        self.H128 = sylvester(GROUP, device)
        self.HG = sylvester(self.G, device)
        self.sqrt_n = float(math.sqrt(self.n))
        self.inv_sqrt_n = _inv32(self.sqrt_n)    # same fp32 constant at both ends (see det_rmsnorm)

    def _butterfly(self, t):
        """t (m, nb, G, 128) -> sum_g HG[g, j] t[:, :, g] for every j, by a fixed-order fast Walsh-Hadamard over g."""
        m = t.shape[0]
        h = 1
        while h < self.G:
            t = t.reshape(m, self.nb, self.G // (2 * h), 2, h, GROUP)
            a, b = t[:, :, :, 0], t[:, :, :, 1]
            t = torch.stack((a + b, a - b), 3)
            h *= 2
        return t.reshape(m, self.nb, self.G, GROUP)

    def inverse(self, q, sc):
        """q (m, d/128, 128) integer codes in the rotated domain, sc (m, d/128, 1) scales -> y (m, d) float32."""
        m = q.shape[0]
        qs = q.reshape(m, self.d) * self.s                     # exact (sign flips)
        qs = qs.reshape(m, self.nb, self.G, GROUP)
        I = qs @ self.H128                                       # exact integers
        T = sc.reshape(m, self.nb, self.G, 1) * I                # one rounding per entry
        T = self._butterfly(T)
        return (T * self.inv_sqrt_n).reshape(m, self.d)


def dequant_det(kind, q, sc, rot):
    """Receiver reconstruction of a message (kind 'G' or 'H')."""
    if kind == "G":
        return (q * sc).reshape(q.shape[0], -1)
    return rot.inverse(q, sc)

