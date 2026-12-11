# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Decoder-layer forward of the attention-expert split with per-hop quantizers, for the models of models.py.

With r the residual multiplier of the model (1 for OLMoE, 0.22 for Granite):
    mirror:      a = r Attn(LN1(x));  x' = x + P_u + Q_u(a - P_u + eta_u c_u);  z = LN2(x');  m = r MoE(z);
                 x+ = x' + P_d + Q_d(m - P_d + eta_d c_d)
    memoryless:  a = r Attn(LN1(x));  x' = x + a;  z = LN2(x');  m = r MoE(route z, experts Q_u(z));
                 x+ = x' + P_d + Q_d(m - P_d + eta_d c_d)       (P_d reads the received Q_u(z))
P_u, P_d are the predictors (predictor.Predictor, None = no prediction), c_u, c_d the quantization errors that the
senders keep from their previous message of the same token (error feedback with weights eta_u, eta_d). With all
quantizers exact both splits are bitwise equal to the reference forward.

Options
  erase : erasures detected at the receiver, dict(mode='indep'|'burst', p, seed). indep: every message (one token, one
          hop) is erased with probability p; burst: all messages of one sequence at one hop are erased together with
          probability p. The mask of (forward call, layer, link) comes from a generator seeded by (seed, call, layer,
          link), so every scheme sees the same erasures. Recovery (the sender learns the erasure from a NACK):
            mirror      both ends add the prediction alone (zero if the hop has no prediction), the sender keeps the
                        whole quantizer input as its error (Proposition 1(d));
            memoryless  uplink erased: the edge server has no expert input and sends nothing, the device adds
                        P_d(Q(z)) (zero without prediction), the edge server keeps its error; downlink erased: the
                        device adds the same prediction, the edge server keeps the whole quantizer input as its error.
  det   : deterministic RMSNorm (detops.det_rmsnorm) for the norms that both ends of the mirrored split evaluate; the
          deterministic inverse rotation is a property of the quantizers (quant.Quant2(det=True)).
"""
import torch

from . import detops as DO
from . import models as MD
from . import olmoe as M

_ORIG = {}
CTX_SPLIT = [None]


class Split:
    """scheme 'mirror' | 'memoryless'; qu, qd: lists over layers of quantizers (callable(x2d, valid) or None = exact).
    capture: callable(l, h, a, z, m) with (N, D) tensors on valid tokens, or None (a and m include r).
    ef_u, ef_d: error-feedback weights (0 = off), pu, pd: lists over layers of predictors or None."""

    def __init__(self, scheme, qu=None, qd=None, capture=None, ef_u=0.0, ef_d=0.0, pu=None, pd=None, erase=None,
                 det=False):
        assert scheme in ("mirror", "memoryless")
        assert not (ef_u and scheme != "mirror")
        assert not (pu is not None and scheme != "mirror")
        self.scheme = scheme
        self.qu, self.qd = qu, qd
        self.capture = capture
        self.ef_u, self.ef_d = float(ef_u), float(ef_d)
        self.pu, self.pd = pu, pd
        self.erase = erase
        self.det = det
        self.cu = self.cd = None
        self.call = 0
        self.stats = dict(msgs_u=0, msgs_d=0, erased_u=0, erased_d=0)

    def mask(self, l, link, shape, device):
        """bool (B, T) erasure mask of this forward call for layer l and link ('u' / 'd') on valid tokens, or None."""
        e = self.erase
        if e is None or e.get("p", 0) <= 0:
            return None
        B, T = shape[0], shape[1]
        g = torch.Generator().manual_seed(int(e.get("seed", 1111)) * 1000003 + self.call * 4099 + l * 2
                                          + (link == "d"))
        if e["mode"] == "indep":
            m = torch.rand(B, T, generator=g) < e["p"]
        else:
            m = (torch.rand(B, 1, generator=g) < e["p"]).expand(B, T)
        m = m.to(device)
        v = M.CTX.valid
        if v is not None:
            m = m & v.reshape(B, T)
        return m


def _norm(S, norm, x):
    return DO.det_rmsnorm(norm, x) if S.det else norm(x)


def _nvalid(x):
    v = M.CTX.valid
    return int(v.sum()) if v is not None else x.shape[0] * x.shape[1]


def _code(S, q, pred, x_in, t, carry, beta, erased=None, keep=None):
    """Codes the increment t of one hop. Returns (increment added by both ends, new error of the sender).
    pred: predictor or None (reads x_in); erased: bool (B, T) or None; keep: bool (B, T) tokens whose error stays
    unchanged (memoryless uplink erasure)."""
    if q is None:
        return t, None
    D = t.shape[-1]
    p = pred(x_in.reshape(-1, D)).reshape(t.shape) if pred is not None else None
    v = t.float() - p if p is not None else t.float()
    if beta and carry is not None:
        v = v + beta * carry
    qv = q(v.reshape(-1, D), M.CTX.valid).reshape(t.shape)
    if erased is not None:
        qv = torch.where(erased[..., None], torch.zeros_like(qv), qv)
    inc = (qv + p).to(t.dtype) if p is not None else qv.to(t.dtype)
    if not beta:
        return inc, None
    eff = inc.float() - p if p is not None else inc.float()
    new = v - eff
    if keep is not None:
        old = carry if carry is not None else torch.zeros_like(new)
        new = torch.where(keep[..., None], old, new)
    return inc, new


def _forward(self, hidden_states, **kwargs):
    S = CTX_SPLIT[0]
    info = MD.INFO[0]
    l = MD.layer_index(self)
    x = hidden_states
    if l == 0:
        S.cu = S.cd = None
        S.call += 1
    qu = S.qu[l] if S.qu is not None else None
    qd = S.qd[l] if S.qd is not None else None
    pu = S.pu[l] if S.pu is not None else None
    pd = S.pd[l] if S.pd is not None else None
    h = _norm(S, self.input_layernorm, x) if S.scheme == "mirror" else self.input_layernorm(x)
    a, _ = self.self_attn(hidden_states=h, **kwargs)
    if info.rm != 1.0:
        a = a * info.rm
    eu = S.mask(l, "u", x.shape, x.device) if qu is not None else None
    if qu is not None:
        S.stats["msgs_u"] += _nvalid(x)
        if eu is not None:
            S.stats["erased_u"] += int(eu.sum())
    if S.scheme == "mirror":
        inc, S.cu = _code(S, qu, pu, h, a, S.cu, S.ef_u, eu)
        xp = x + inc
        z = _norm(S, self.post_attention_layernorm, xp)
        zin = z
        m = info.moe(self, z, z)
    else:
        xp = x + a
        z = self.post_attention_layernorm(xp)
        zin = _apply(qu, z)
        m = info.moe(self, z, zin)
    if info.rm != 1.0:
        m = m * info.rm
    if S.capture is not None:
        v = M.CTX.valid
        f = lambda t: t.reshape(-1, t.shape[-1])[v] if v is not None else t.reshape(-1, t.shape[-1])  # noqa: E731
        S.last_xp = f(xp)
        S.capture(l, f(h), f(a), f(z), f(m))
    ed = S.mask(l, "d", x.shape, x.device) if qd is not None else None
    if qd is not None:
        S.stats["msgs_d"] += _nvalid(x)
        if ed is not None:
            S.stats["erased_d"] += int(ed.sum())
    if S.scheme == "memoryless" and eu is not None:
        # uplink erased: the edge server has no expert input and sends nothing; the device adds P_d(Q(z)) (zero
        # without prediction); the edge server keeps its error for these tokens
        if qd is None:
            inc = torch.where(eu[..., None], torch.zeros_like(m), m)
            return xp + inc
        e_all = eu if ed is None else (ed | eu)
        inc, S.cd = _code(S, qd, pd, zin, m, S.cd, S.ef_d, e_all, keep=eu)
        return xp + inc
    inc, S.cd = _code(S, qd, pd, zin, m, S.cd, S.ef_d, ed)
    return xp + inc


def _apply(q, t):
    if q is None:
        return t
    flat = t.reshape(-1, t.shape[-1])
    return q(flat, M.CTX.valid).to(t.dtype).reshape(t.shape)


def set_split(model, state):
    """Activate a Split state (None restores the original decoder forward of the loaded model)."""
    cls = MD.INFO[0].dec_cls
    key = cls.__name__
    _ORIG.setdefault(key, cls.forward)
    CTX_SPLIT[0] = state
    cls.forward = _forward if state is not None else _ORIG[key]


def load(name="olmoe"):
    return MD.load(name)
