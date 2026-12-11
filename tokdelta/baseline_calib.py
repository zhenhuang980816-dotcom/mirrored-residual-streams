# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Static codecs of the baselines per-channel int and PCA + PQ, fitted on the calibration texts of OLMoE.

    python -m tokdelta.baseline_calib --out RUNS/baseline_codecs [--limit N]

An uncoded forward of the calibration texts through the attention-expert split captures, per layer, the residual
stream x'_l after the attention (uplink message) and the MoE increment m_l (downlink message). Per layer and stream:
the per-channel uniform quantizers (mean and standard deviation on the training texts, clip chosen per bit width on the
held-out texts) and PCA + PQ at five rates. Files: L{l}_{xp|m}.pt = dict(uq=dict(mean, std, c={b: c}),
pq=dict(mean, basis (D, dmax) float32, rates={R: dict(d, cb)})); summary.json with the held-out distortions.
"""
import argparse
import os
import time

import numpy as np
import torch

from . import codec as Q
from . import olmoe as M
from .common import C_GRID, D, N_LAYERS, RATES, UBITS, write_json
from .prepare import calib_sequences

STREAMS = ("xp", "m")


class Cap:
    def __init__(self, n_tok, dtype):
        self.buf = {k: [torch.empty((n_tok, D), dtype=dtype) for _ in range(N_LAYERS)] for k in STREAMS}
        self.pos = 0
        self.n = 0

    def __call__(self, l, xp, a, m):
        v = M.CTX.valid
        for k, t in (("xp", xp), ("m", m)):
            tv = t.reshape(-1, t.shape[-1])[v]
            self.n = tv.shape[0]
            self.buf[k][l][self.pos:self.pos + self.n] = tv.to("cpu", torch.float16)


def capture(model, seqs, dev):
    n_tok = sum(len(s[0]) for s in seqs)
    cap = Cap(n_tok, torch.float16)
    held = np.empty(n_tok, bool)
    M.set_s1(model, M.S1("plain", capture=cap))
    try:
        for bt in M.batches([len(s[0]) for s in seqs]):
            ids, att = M.pad_right([seqs[i][0] for i in bt], dev)
            M.hidden_last(model, ids, att)
            k = cap.pos
            for i in bt:
                n = len(seqs[i][0])
                held[k:k + n] = seqs[i][2]
                k += n
            assert k - cap.pos == cap.n
            cap.pos = k
    finally:
        M.set_s1(model, None)
    assert cap.pos == n_tok
    return cap, held


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0, help="calibration texts per source (0 = all)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    tok, model = M.load()
    dev = model.model.embed_tokens.weight.device
    seqs = calib_sequences(tok, a.limit)
    cap, held = capture(model, seqs, dev)
    print(f"capture: {len(seqs)} sequences, {cap.pos} tokens in {time.time() - t0:.0f} s", flush=True)
    heldd = torch.from_numpy(held).to(dev)
    summ = dict(n_tokens=int(cap.pos), layers=[])
    for l in range(N_LAYERS):
        ls = {}
        X = {k: cap.buf[k][l].to(dev) for k in STREAMS}
        for k in STREAMS:
            u = Q.fit_uniform(X[k][~heldd], X[k][heldd], UBITS, C_GRID)
            f = Q.fit_stream(X[k][~heldd], X[k][heldd], RATES, 2048, eig64=True)
            dmax = max(f["rates"][r]["d"] for r in RATES)
            torch.save(dict(uq=dict(mean=u["mean"].cpu(), std=u["std"].cpu(), c={b: u["bits"][b]["c"] for b in UBITS}),
                            pq=dict(mean=f["mean"].cpu(), basis=f["eigvec"][:, :dmax].cpu(),
                                    rates={r: dict(d=f["rates"][r]["d"], cb=f["rates"][r]["cb"].cpu()) for r in RATES})),
                       os.path.join(a.out, f"L{l}_{k}.pt"))
            ls[k] = dict(uq={str(b): dict(c=u["bits"][b]["c"], dist=u["bits"][b]["dist"][u["bits"][b]["c"]])
                             for b in UBITS},
                         pq={str(r): dict(d=f["rates"][r]["d"], dist=f["rates"][r]["dist"][f["rates"][r]["d"]])
                             for r in RATES})
            del f, u
        summ["layers"].append(ls)
        del X
        torch.cuda.empty_cache()
        print(f"layer {l}: pq256 dist x' {ls['xp']['pq']['256']['dist']:.3f} m {ls['m']['pq']['256']['dist']:.3f} "
              f"({time.time() - t0:.0f} s)", flush=True)
        write_json(os.path.join(a.out, "summary.json"), summ)
    print(f"BASELINE_CALIB_DONE {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
