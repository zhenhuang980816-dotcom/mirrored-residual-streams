# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Test evaluation of the baselines per-channel int and PCA + PQ on OLMoE (memoryless split, both links coded).

    python -m tokdelta.baseline_eval --conds M-u8-Dq:M-pq256-Dq --codecs RUNS/baseline_codecs --out RUNS/baseline_eval

Condition M-<fam>-Dq: the uplink carries the residual stream x'_l coded by the static codec <fam> of baseline_calib.py,
the edge server normalizes the reconstruction into the expert input, the device routes on the exact x'_l, and the
downlink carries the MoE increment coded by the codec <fam> of m_l. fam: u<b> per-channel int with b in 2, 3, 4, 6, 8,
pq<R> PCA + PQ with R in 64, 128, 256, 512, 1024 bits per message. Per condition <out>/<cond>/<bench>.jsonl (raw
records) and <bench>_meta.json (bits of one uplink and one downlink message, codec file sha256, timing). The routing
decision adds 176 bits per token and layer (counted by the analysis).
"""
import argparse
import hashlib
import io
import os
import time

import torch

from . import benchmarks as E
from . import codec as Q
from . import olmoe as M
from .common import BENCHES, N_LAYERS, baseline_bits, write_json, write_jsonl

_SHA = {}


def load_hashed(path):
    with open(path, "rb") as fh:
        b = fh.read()
    _SHA[path] = hashlib.sha256(b).hexdigest()
    return torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)


def make_q(z, fam, dev):
    if fam[0] == "u":
        b = int(fam[1:])
        u = z["uq"]
        return Q.UQ(u["mean"].to(dev), u["std"].to(dev), u["c"][b], b)
    r = int(fam[2:])
    pz = z["pq"]
    d = pz["rates"][r]["d"]
    return Q.PQ(pz["mean"].to(dev), pz["basis"][:, :d].contiguous().to(dev), pz["rates"][r]["cb"].to(dev))


def setup(fam, root, dev):
    files, qup, qdown = [], [], []
    for l in range(N_LAYERS):
        f = os.path.join(root, f"L{l}_xp.pt")
        fm = os.path.join(root, f"L{l}_m.pt")
        qup.append(make_q(load_hashed(f), fam, dev))
        qdown.append(make_q(load_hashed(fm), fam, dev))
        files += [f, fm]
    return M.S1("M", qup=qup, qdown=qdown), files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--conds", required=True, help="colon-separated conditions M-<fam>-Dq")
    p.add_argument("--out", required=True)
    p.add_argument("--codecs", required=True)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    t0 = time.time()
    tok, model = M.load()
    dev = model.model.embed_tokens.weight.device
    data = {b: E.items(tok, b, a.limit) for b in BENCHES}
    for cn in a.conds.split(":"):
        sch, fam, down = cn.split("-")
        assert sch == "M" and down == "Dq", cn
        cdir = os.path.join(a.out, cn)
        os.makedirs(cdir, exist_ok=True)
        todo = [b for b in BENCHES if not os.path.exists(os.path.join(cdir, f"{b}.jsonl"))]
        if not todo:
            continue
        t1 = time.time()
        state, files = setup(fam, a.codecs, dev)
        setup_s = time.time() - t1
        for b in todo:
            rows, seqs = data[b]
            t2 = time.time()
            M.set_s1(model, state)
            try:
                if b == "mmlu":
                    res, nonfin = E.run_mmlu(model, tok, rows, seqs, dev)
                else:
                    res, nonfin = E.run_choice(model, tok, rows, seqs, b, dev)
            finally:
                M.set_s1(model, None)
            t3 = time.time()
            nb = baseline_bits(fam)
            write_json(os.path.join(cdir, f"{b}_meta.json"),
                       dict(cond=cn, bench=b, n_items=len(res), s1_up_down_bits=[nb, nb],
                            codec_files={os.path.relpath(f, a.codecs): _SHA[f] for f in files},
                            setup_s=setup_s, run_s=t3 - t2, nonfinite=nonfin, limit=a.limit))
            write_jsonl(os.path.join(cdir, f"{b}.jsonl"), res)
            print(f"{cn} {b}: {len(res)} items, run {t3 - t2:.1f} s, non-finite {nonfin}", flush=True)
        torch.cuda.empty_cache()
    print(f"EVAL_DONE {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
