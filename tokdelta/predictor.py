# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Fixed-point linear predictor of an increment from the state that the receiver holds.

y = W x + c with W (D x D) and c (D,) fitted by ridge regression on calibration data. Both ends must obtain the same
prediction bit for bit, so the predictor is evaluated in integer arithmetic: W is quantized per output column to int8
(fp32 scale per column), the input x per group of 128 entries to int8 (scale = max |x| / 127 per group, rounded to
fp16), the products are summed per group, which is exact in float32 because every partial sum is an integer of
magnitude at most 128 * 127 * 127 < 2^24, and the groups are then combined in a fixed order. The result therefore
does not depend on the summation order of the hardware.
"""
import torch

GROUP = 128


class Predictor:
    def __init__(self, W, c, chunk=4096):
        """W (D, D) maps x (row vector) to y = x @ W + c, i.e., W[i, j] multiplies x_i for output j."""
        W = W.float()
        self.D = W.shape[0]
        s = (W.abs().amax(0) / 127.0).clamp(min=1e-30)
        self.sw = s
        self.Wq = torch.round(W / s).clamp(-127, 127).reshape(self.D // GROUP, GROUP, self.D).contiguous()
        self.c = c.float()
        self.chunk = chunk
        self.Wf = W

    @torch.no_grad()
    def float_pred(self, x):
        """Floating-point reference x @ W + c (float32), for checking the fixed-point evaluation."""
        return x.float() @ self.Wf + self.c

    @torch.no_grad()
    def __call__(self, x):
        """x (n, D) any float dtype -> float32 prediction (n, D)."""
        n = x.shape[0]
        G = self.D // GROUP
        out = torch.empty(n, self.D, dtype=torch.float32, device=x.device)
        for i in range(0, n, self.chunk):
            v = x[i:i + self.chunk].float().reshape(-1, G, GROUP)
            sx = (v.abs().amax(-1, keepdim=True) / 127.0).clamp(max=65504.0).half().float()
            sx = torch.where(sx > 0, sx, torch.ones_like(sx))
            q = torch.round(v / sx).clamp(-127, 127)
            P = torch.einsum("ngk,gkj->ngj", q, self.Wq)              # exact integers in float32
            y = torch.zeros(v.shape[0], self.D, dtype=torch.float32, device=x.device)
            for g in range(G):                                          # fixed combination order
                y = y + sx[:, g] * P[:, g]
            out[i:i + self.chunk] = y * self.sw + self.c
        return out


def load(path, device):
    """Predictors from a predfit file: (pu, pd) lists over layers."""
    z = torch.load(path, map_location="cpu", weights_only=False)
    pu = [Predictor(W.to(device), c.to(device)) for W, c in zip(z["Wu"], z["cu"])]
    pd = [Predictor(W.to(device), c.to(device)) for W, c in zip(z["Wd"], z["cd"])]
    return pu, pd
