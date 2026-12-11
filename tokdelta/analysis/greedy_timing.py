# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""CPU time of the greedy allocation with a heap on the hop table of OLMoE (equal rates), Section V-B.

    python -m tokdelta.analysis.greedy_timing --out paper_results/timing/greedy.json [--reps 300]

The heap version and the linear scan of offline_checks.greedy visit the same points; the median time of the heap
version over reps runs is reported.
"""
import argparse
import heapq
import json
import time

import numpy as np

from . import offline_checks as OC


def heap_pass(tab, tau):
    keys = sorted(tab)
    hulls = {k: OC.hull([(tau[k] * OC.msg(b), tab[k][b]) for b in list(OC.BITS) + [16]]) for k in keys}
    pos = dict.fromkeys(keys, 0)
    cost = sum(h[0][0] for h in hulls.values())
    kl = sum(h[0][1] for h in hulls.values())
    hp = []

    def push(k):
        if pos[k] + 1 < len(hulls[k]):
            (c0, v0), (c1, v1) = hulls[k][pos[k]], hulls[k][pos[k] + 1]
            heapq.heappush(hp, (-(v0 - v1) / (c1 - c0), k))

    for k in keys:
        push(k)
    fr = [(cost, kl)]
    while hp:
        _, k = heapq.heappop(hp)
        (c0, v0), (c1, v1) = hulls[k][pos[k]], hulls[k][pos[k] + 1]
        pos[k] += 1
        cost += c1 - c0
        kl += v1 - v0
        fr.append((cost, kl))
        push(k)
    return fr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=300)
    a = ap.parse_args()
    t, _ = OC.tables()
    tab = OC.best(t)
    tau = {k: 1.0 for k in tab}
    fh, fl = heap_pass(tab, tau), OC.greedy(tab, tau)
    th, tl = [], []
    for _ in range(a.reps):
        t0 = time.perf_counter()
        heap_pass(tab, tau)
        th.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        OC.greedy(tab, tau)
        tl.append(time.perf_counter() - t0)
    out = dict(heap_ms_median=1e3 * float(np.median(th)), heap_ms_max=1e3 * max(th),
               linear_ms_median=1e3 * float(np.median(tl)), n_moves_heap=len(fh) - 1, n_moves_linear=len(fl) - 1,
               n_hops=len(tab), same_end=bool(abs(fh[-1][0] - fl[-1][0]) < 1e-6 and abs(fh[-1][1] - fl[-1][1]) < 1e-12),
               reps=a.reps)
    json.dump(out, open(a.out, "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main()
