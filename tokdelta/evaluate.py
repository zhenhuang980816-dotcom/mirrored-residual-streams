# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Test evaluation of hop configurations on MMLU, ARC-Challenge and HellaSwag.

    python -m tokdelta.evaluate --spec configs.json --names n1:n2 --out DIR [--model olmoe] [--pred pred.pt]
                                [--limit N]

configs.json: {name: dict(scheme, kind, bu [one entry per layer], bd [...], ef_u, ef_d, erase, det)}. A hop entry is an
integer bit width (16 or null = exact) or a mode string '[P][O](G|H)<bits>[k<k>]': P adds the prediction, G or H the
quantizer without or with rotation, O sends the k (default 8) entries of largest magnitude in fp16 with their
indices, e.g. 'PH4', 'H5', 'OH4k8'. erase: dict(mode='indep'|'burst', p, seed) (split.Split); det: deterministic norms
and inverse rotation. names 'ALL' evaluates every entry, 'ALL:i:n' every n-th entry from the i-th.
Per configuration DIR/<name>/<bench>.jsonl (raw records) and <bench>_meta.json (spec, bits, hop distortions, erasure
counts, timing). Finished (name, bench) files are skipped, so a rerun resumes.
"""
import argparse
import json
import os
import re
import time

import torch

from . import benchmarks as E
from . import detops as DO
from . import quant as Qz
from . import split as S
from .common import BENCHES, ROUTE_BITS, TOKEN_ID_BITS, write_json, write_jsonl

_ENT = re.compile(r"^(P?)(O?)([GH])(\d+)(?:k(\d+))?$")


def parse(b, default_kind):
    """entry -> (kind, bits, predicted, outlier): 4 -> (default, 4, False, None); 'PH4' -> ('H', 4, True, None);
    'OH4k8' -> ('H', 4, False, ('O', 8))."""
    if b is None:
        return None
    if not isinstance(b, str):
        return default_kind, int(b), False, None
    m = _ENT.match(b)
    if not m:
        raise ValueError(b)
    out = ("O", int(m.group(5) or 8)) if m.group(2) else None
    return m.group(3), int(m.group(4)), bool(m.group(1)), out


def bits(spec, d):
    """(uplink bits summed over layers, downlink bits summed over layers, side bits) per token."""
    L = len(spec["bu"])

    def one(b):
        if b is None:
            return 16 * d
        _, nb, _, out = parse(b, spec["kind"])
        return Qz.msg_bits2(d, nb, out)
    up = sum(one(b) for b in spec["bu"])
    dn = sum(one(b) for b in spec["bd"])
    side = TOKEN_ID_BITS if spec["scheme"] == "mirror" else ROUTE_BITS * L
    return up, dn, side


def build(spec, R, rot, preds=None):
    det = bool(spec.get("det", False))

    def mk(b):
        if b is None:
            return None
        kind, nb, _, out = parse(b, spec["kind"])
        if nb >= 16:
            return None
        q = Qz.Quant2(kind, nb, R=R if kind == "H" else None, rot=rot, det=det, outlier=out)
        q.acc = Qz.Acc()
        return q
    qu = [mk(b) for b in spec["bu"]]
    qd = [mk(b) for b in spec["bd"]]
    L = len(spec["bu"])

    def plist(entries, flag, which):
        use = [spec.get(flag, False) or (b is not None and parse(b, spec["kind"])[2] and parse(b, spec["kind"])[1] < 16)
               for b in entries]
        if not any(use):
            return None
        if preds is None:
            raise SystemExit("spec needs predictors: pass --pred")
        return [preds[which][l] if use[l] else None for l in range(L)]
    pu = plist(spec["bu"], "pred_u", 0)
    pd = plist(spec["bd"], "pred_d", 1)
    st = S.Split(spec["scheme"], qu=qu, qd=qd, ef_u=spec.get("ef_u", 0.0), ef_d=spec.get("ef_d", 0.0), pu=pu, pd=pd,
                 erase=spec.get("erase"), det=det)
    return st, qu, qd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", required=True)
    p.add_argument("--names", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--benches", default=":".join(BENCHES))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--model", default="olmoe")
    p.add_argument("--pred", default="")
    a = p.parse_args()
    specs = json.load(open(a.spec))
    if a.names.startswith("ALL"):
        names = list(specs)
        if a.names != "ALL":
            _, i, n = a.names.split(":")
            names = names[int(i)::int(n)]
    else:
        names = a.names.split(":")
    t0 = time.time()
    tok, model, info = S.load(a.model)
    dev = model.model.embed_tokens.weight.device
    R = Qz.hadamard(info.d, device=dev)
    rot = DO.DetRot(info.d, device=dev)
    preds = None
    if a.pred:
        from . import predictor as PR
        preds = PR.load(a.pred, dev)
    os.makedirs(a.out, exist_ok=True)
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)
    benches = a.benches.split(":")
    data = {b: E.items(tok, b, a.limit) for b in benches}
    for nm in names:
        spec = specs[nm]
        cdir = os.path.join(a.out, nm)
        os.makedirs(cdir, exist_ok=True)
        for b in benches:
            path = os.path.join(cdir, f"{b}.jsonl")
            if os.path.exists(path):
                print(f"{nm} {b}: exists, skipped", flush=True)
                continue
            st, qu, qd = build(spec, R, rot, preds)
            rows, seqs = data[b]
            t2 = time.time()
            S.set_split(model, st)
            try:
                if b == "mmlu":
                    res, nonfin = E.run_mmlu(model, tok, rows, seqs, dev)
                else:
                    res, nonfin = E.run_choice(model, tok, rows, seqs, b, dev)
            finally:
                S.set_split(model, None)
            t3 = time.time()
            up, dn, side = bits(spec, info.d)
            extra = dict(erase_stats=st.stats)
            write_json(os.path.join(cdir, f"{b}_meta.json"),
                       dict(name=nm, model=a.model, spec=spec, bench=b, n_items=len(res), bits_up=up, bits_dn=dn,
                            bits_side=side,
                            dist_up=[q.acc.dump() if q is not None else None for q in qu],
                            dist_dn=[q.acc.dump() if q is not None else None for q in qd],
                            run_s=t3 - t2, nonfinite=nonfin, limit=a.limit,
                            max_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30, **extra))
            write_jsonl(path, res)
            print(f"{nm} {b}: {len(res)} items, run {t3 - t2:.1f} s, non-finite {nonfin} {extra}", flush=True)
        torch.cuda.empty_cache()
    print(f"EVAL_DONE {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
