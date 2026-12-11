# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Test items and scoring forwards of MMLU (five examples), ARC-Challenge and HellaSwag.

items(tok, bench, limit) reads DATA/test_<bench>.jsonl (prepare.py) and encodes the prompts; run_mmlu returns the
log-probabilities of the four answer letters per question; run_choice returns the summed log-probability and the
character length of every candidate ending. The accuracies and the answer divergence follow from these raw records
(analysis/numbers.py).
"""
import os

import torch

from . import olmoe as M
from . import prompts as P
from .common import DATA, read_jsonl


def items(tok, bench, limit=0):
    rows = read_jsonl(os.path.join(DATA, f"test_{bench}.jsonl"))
    if limit:
        rows = rows[:limit]
    if bench == "mmlu":
        return rows, [tok.encode(P.mmlu_prompt(r), add_special_tokens=False) for r in rows]
    seqs = []
    for i, r in enumerate(rows):
        ctx = P.arc_context(r) if bench == "arc" else P.hs_context(r)
        chs = P.arc_choices(r) if bench == "arc" else P.hs_choices(r)
        for j, c in enumerate(chs):
            a, b = P.encode_pair(tok, ctx, " " + c)
            seqs.append((i, j, a + b, len(a)))
    return rows, seqs


@torch.no_grad()
def run_mmlu(model, tok, rows, prompts, dev):
    letters = [tok.encode(" " + c, add_special_tokens=False) for c in "ABCD"]
    assert all(len(x) == 1 for x in letters), letters
    lid = torch.tensor([x[0] for x in letters], device=dev)
    out, nonfin = [None] * len(rows), 0
    for bt in M.batches([len(p) for p in prompts]):
        ids, att = M.pad_right([prompts[i] for i in bt], dev)
        h = M.hidden_last(model, ids, att)
        last = att.sum(1) - 1
        lp = M.logprobs_at(model, h, torch.arange(len(bt), device=dev), last)
        nonfin += int((~torch.isfinite(lp)).sum())
        sel = lp[:, lid].cpu().tolist()
        for k, i in enumerate(bt):
            r = rows[i]
            out[i] = dict(id=r["id"], subject=r["subject"], answer=r["answer"], lp=sel[k], ntok=len(prompts[i]))
    return out, nonfin


@torch.no_grad()
def run_choice(model, tok, rows, seqs, bench, dev):
    lp_sum = [[None] * (len(P.arc_choices(r)) if bench == "arc" else 4) for r in rows]
    ntok = [list(x) for x in lp_sum]
    nonfin = 0
    for bt in M.batches([len(s[2]) for s in seqs]):
        ids, att = M.pad_right([seqs[i][2] for i in bt], dev)
        h = M.hidden_last(model, ids, att)
        rr, cc, tg, owner = [], [], [], []
        for k, i in enumerate(bt):
            _, _, s, c = seqs[i]
            for t in range(c, len(s)):
                rr.append(k)
                cc.append(t - 1)
                tg.append(s[t])
                owner.append(k)
        lp = M.logprobs_at(model, h, torch.tensor(rr, device=dev), torch.tensor(cc, device=dev),
                           torch.tensor(tg, device=dev))
        nonfin += int((~torch.isfinite(lp)).sum())
        sums = torch.zeros(len(bt), dtype=torch.float64, device=dev).index_add_(
            0, torch.tensor(owner, device=dev), lp.double()).cpu().tolist()
        for k, i in enumerate(bt):
            it, j, s, c = seqs[i]
            lp_sum[it][j] = sums[k]
            ntok[it][j] = len(s) - c
    out = []
    for it, r in enumerate(rows):
        chs = P.arc_choices(r) if bench == "arc" else P.hs_choices(r)
        gold = P.arc_gold(r) if bench == "arc" else P.hs_gold(r)
        out.append(dict(id=r["id"], gold=gold, lp=lp_sum[it], ntok=ntok[it], nchar=[len(c) for c in chs]))
    return out, nonfin
