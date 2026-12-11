# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""The two ends of TokDelta in two processes on different hardware (Section VI-C, Table III).

    python -m tokdelta.twoproc --model olmoe --pred pred.pt --spec SPECFILE --name mir-P-a16k-ef --out twoproc.json
                               [--n-pos 4096] [--p 0.0]

The device role runs in this process on the CPU (fp16 weights; embedding, attention, norms, LM head); the edge role runs
in a spawned process on the GPU (embedding, norms, routers, experts). They exchange only the token indices (once per
token) and, per hop, the quantized message (int8 codes and fp16 group scales). Erasures (probability --p per message,
independent) are drawn from a generator seeded as in split.Split.mask (seed, sequence, layer, link); the receiver
detects an erasure and the sender learns it, so both ends apply Proposition 1(d).
Both ends use the deterministic operators of detops.py for the norms and the inverse rotation and predictor.py for the
predictors, whose integer weights are computed once on the CPU and shipped to the edge server; the forward rotation is
evaluated by the sender alone (dense product on its own hardware).
A separate verification channel carries the edge copy after every hop; the device counts the entries that differ from
its own copy (not part of the protocol, no bits counted).
At the end the edge server computes, on the GPU, the next-token KL divergence to the uncoded model of (i) the final
hidden states of the device in the two-process run and (ii) the single-process deterministic run (split.Split with
det=True and the same erasures).
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import torch


def mask_for(p, seed, call, l, link, T):
    """Same generator calls as split.Split.mask for a (1, T) batch, independent erasures."""
    if p <= 0:
        return torch.zeros(T, dtype=torch.bool)
    g = torch.Generator().manual_seed(int(seed) * 1000003 + call * 4099 + l * 2 + (link == "d"))
    return (torch.rand(1, T, generator=g) < p)[0]


def parse_entry(b, default_kind):
    from . import evaluate as EQ2
    kind, bits, pred, out = EQ2.parse(b, default_kind)
    assert out is None
    return kind, bits, pred


def encode(kind, bits, v, R):
    from . import detops as DO
    xr = v @ R if kind == "H" else v
    q, sc = DO.gq_codes(xr, bits)
    return q.to(torch.int8), sc.half()


def decode(kind, q, sc, rot, erased):
    from . import detops as DO
    y = DO.dequant_det(kind, q.float(), sc.float(), rot)
    return torch.where(erased[:, None], torch.zeros_like(y), y)


def load_cpu(name):
    """models.load without moving to the GPU (device role)."""
    from .common import GRANITE_WEIGHTS
    from . import models as MD
    from . import prompts as P
    if name == "olmoe":
        from . import olmoe as M
        from transformers.models.olmoe import modeling_olmoe as mo
        tok, model = M.load(device="cpu")
        info = MD.Info(name="olmoe", d=2048, n_layers=16, rm=1.0, bos="<|endoftext|>", dec_cls=mo.OlmoeDecoderLayer,
                       emb_mult=1.0)
    else:
        from transformers import AutoTokenizer, GraniteMoeForCausalLM
        from transformers.models.granitemoe import modeling_granitemoe as gm
        tok = AutoTokenizer.from_pretrained(GRANITE_WEIGHTS)
        model = GraniteMoeForCausalLM.from_pretrained(GRANITE_WEIGHTS, dtype=torch.float16, attn_implementation="sdpa",
                                                      experts_implementation="eager")
        model.eval()
        model.requires_grad_(False)
        cfg = model.config
        info = MD.Info(name="granite", d=cfg.hidden_size, n_layers=cfg.num_hidden_layers,
                       rm=float(cfg.residual_multiplier), bos=tok.bos_token, dec_cls=gm.GraniteMoeDecoderLayer,
                       emb_mult=float(cfg.embedding_multiplier))
    P.BOS = info.bos
    MD.INFO[0] = info
    return tok, model, info


def moved(p, dev):
    from . import predictor as PR
    q = PR.Predictor.__new__(PR.Predictor)
    q.D, q.chunk = p.D, p.chunk
    q.sw, q.Wq, q.c, q.Wf = p.sw.to(dev), p.Wq.to(dev), p.c.to(dev), p.Wf.to(dev)
    return q


# ------------------------------------------------------------------------------------------------ edge (GPU)
def edge_main(conn, a):
    torch.set_num_threads(2)
    from . import detops as DO
    from . import evaluate as EQ2
    from . import olmoe as M
    from . import predictor as PR
    from . import quant as Qz
    from . import split as S
    tok, model, info = S.load(a.model)
    dev = torch.device("cuda")
    emb_mult = float(getattr(model.config, "embedding_multiplier", 1.0)) if a.model == "granite" else 1.0
    R = Qz.hadamard(info.d, device=dev)
    rot = DO.DetRot(info.d, device=dev)
    # the integer weights and scales are computed once (on the CPU, as the device does) and shipped to the edge, so both
    # ends hold the same integer predictors (2026-11-13; before, each end quantized W on its own hardware)
    pu, pd = (([moved(p, dev) for p in ps]) for ps in PR.load(a.pred, "cpu"))
    pu, pd = list(pu), list(pd)
    spec = json.load(open(a.spec))[a.name]
    layers = model.model.layers
    conn.send(("ready", torch.cuda.get_device_name(0)))
    finals, seqs = [], []
    while True:
        msg = conn.recv()
        if msg[0] == "end":
            break
        _, call, ids = msg
        seqs.append(ids)
        T = len(ids)
        with torch.no_grad():
            x = model.model.embed_tokens(torch.tensor(ids, device=dev)[None])
            if emb_mult != 1.0:
                x = x * emb_mult
            cd = None
            for l in range(info.n_layers):
                ly = layers[l]
                ku, bu, pru = parse_entry(spec["bu"][l], spec["kind"])
                kd, bd, prd = parse_entry(spec["bd"][l], spec["kind"])
                # uplink: receive, add P_u(LN1(x)) + reconstruction (or P_u alone if erased)
                _, q, sc = conn.recv()
                eu = mask_for(a.p, a.seed, call, l, "u", T).to(dev)
                h = DO.det_rmsnorm(ly.input_layernorm, x)
                p = pu[l](h.reshape(-1, info.d)).reshape(1, T, info.d) if pru else None
                y = decode(ku, torch.from_numpy(q).to(dev), torch.from_numpy(sc).to(dev), rot, eu).reshape(1, T, info.d)
                inc = (y + p).to(x.dtype) if p is not None else y.to(x.dtype)
                xp = x + inc
                conn.send(("ver", xp[0].cpu().numpy()))
                # experts on the edge's own copy
                z = DO.det_rmsnorm(ly.post_attention_layernorm, xp)
                m = info.moe(ly, z, z)
                if info.rm != 1.0:
                    m = m * info.rm
                pe = pd[l](z.reshape(-1, info.d)).reshape(1, T, info.d) if prd else None
                v = m.float() - pe if pe is not None else m.float()
                if spec.get("ef_d", 0.0) and cd is not None:
                    v = v + spec["ef_d"] * cd
                q, sc = encode(kd, bd, v.reshape(-1, info.d), R)
                ed = mask_for(a.p, a.seed, call, l, "d", T).to(dev)
                y = decode(kd, q, sc, rot, ed).reshape(1, T, info.d)
                inc = (y + pe).to(x.dtype) if pe is not None else y.to(x.dtype)
                cd = v - (inc.float() - pe if pe is not None else inc.float())
                x = xp + inc
                conn.send(("dn", q.cpu().numpy(), sc.cpu().numpy()))
                conn.send(("ver", x[0].cpu().numpy()))
        _, hfin = conn.recv()
        finals.append(torch.from_numpy(hfin))
    # quality: two-process final hidden states and the single-process deterministic run against the uncoded model
    st, _, _ = EQ2.build(dict(spec, det=True, erase=dict(mode="indep", p=a.p, seed=a.seed)), R, rot, (pu, pd))
    kl2, kl1, cnt, agree2, agree1 = 0.0, 0.0, 0, 0.0, 0.0
    with torch.no_grad():
        for ids, hf in zip(seqs, finals):
            t = torch.tensor(ids, device=dev)[None]
            att = torch.ones_like(t)
            h0 = M.hidden_last(model, t, att)[0]
            S.set_split(model, st)
            try:
                h1 = M.hidden_last(model, t, att)[0]
            finally:
                S.set_split(model, None)
            l0 = torch.log_softmax(model.lm_head(h0).float(), -1)
            l1 = torch.log_softmax(model.lm_head(h1).float(), -1)
            l2 = torch.log_softmax(model.lm_head(hf.to(dev)).float(), -1)
            kl1 += float((l0.exp() * (l0 - l1)).sum())
            kl2 += float((l0.exp() * (l0 - l2)).sum())
            agree1 += float((l1.argmax(-1) == l0.argmax(-1)).sum())
            agree2 += float((l2.argmax(-1) == l0.argmax(-1)).sum())
            cnt += t.shape[1]
    conn.send(("quality", dict(kl_two_process=kl2 / cnt, kl_single_det=kl1 / cnt, top1_agree_two_process=agree2 / cnt,
                               top1_agree_single_det=agree1 / cnt, n_pos=cnt,
                               erased=dict(u=st.stats["erased_u"], d=st.stats["erased_d"],
                                           msgs=st.stats["msgs_u"] + st.stats["msgs_d"]))))
    conn.close()


# ------------------------------------------------------------------------------------------------ device (CPU)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="olmoe")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-pos", type=int, default=4096)
    ap.add_argument("--p", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1111)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    ctx = mp.get_context("spawn")
    conn, child = ctx.Pipe()
    proc = ctx.Process(target=edge_main, args=(child, a))
    proc.start()
    torch.set_num_threads(a.threads)
    from . import detops as DO
    from . import predictor as PR
    from . import quant as Qz
    from .probe import probe_set
    tok, model, info = load_cpu(a.model)
    R = Qz.hadamard(info.d)
    rot = DO.DetRot(info.d)
    pu, pd = PR.load(a.pred, "cpu")
    spec = json.load(open(a.spec))[a.name]
    seqs = probe_set(tok, 24)
    from . import olmoe as M
    order = [i for bt in M.batches([len(s[0]) for s in seqs]) for i in bt]
    chosen, n = [], 0
    for i in order:
        chosen.append(seqs[i][0])
        n += len(seqs[i][0])
        if n >= a.n_pos:
            break
    _, gpu = conn.recv()
    print(f"device on CPU ({torch.get_num_threads()} threads), edge on {gpu}; {len(chosen)} sequences, {n} positions; "
          f"loaded in {time.time() - t0:.0f} s", flush=True)
    stat = dict(diff_entries=[[0, 0] for _ in range(info.n_layers)], hops=0, entries=0,
                erased_u=0, erased_d=0, msgs=0, bytes_up=0, bytes_dn=0)
    state = {}

    def dev_forward(self, hidden_states, **kwargs):
        l = self.self_attn.layer_idx
        x = hidden_states
        T = x.shape[1]
        if l == 0:
            state["cu"] = None
        ku, bu, pru = parse_entry(spec["bu"][l], spec["kind"])
        kd, bd, prd = parse_entry(spec["bd"][l], spec["kind"])
        h = DO.det_rmsnorm(self.input_layernorm, x)
        a_, _ = self.self_attn(hidden_states=h, **kwargs)
        if info.rm != 1.0:
            a_ = a_ * info.rm
        p = pu[l](h.reshape(-1, info.d)).reshape(1, T, info.d) if pru else None
        v = a_.float() - p if p is not None else a_.float()
        if spec.get("ef_u", 0.0) and state["cu"] is not None:
            v = v + spec["ef_u"] * state["cu"]
        q, sc = encode(ku, bu, v.reshape(-1, info.d), R)
        eu = mask_for(a.p, a.seed, state["call"], l, "u", T)
        conn.send(("up", q.numpy(), sc.numpy()))
        stat["bytes_up"] += q.numel() * 1 + sc.numel() * 2
        y = decode(ku, q, sc, rot, eu).reshape(1, T, info.d)
        inc = (y + p).to(x.dtype) if p is not None else y.to(x.dtype)
        state["cu"] = v - (inc.float() - p if p is not None else inc.float())
        xp = x + inc
        _, xe = conn.recv()
        stat["diff_entries"][l][0] += int((xp[0] != torch.from_numpy(xe)).sum())
        z = DO.det_rmsnorm(self.post_attention_layernorm, xp)
        pdv = pd[l](z.reshape(-1, info.d)).reshape(1, T, info.d) if prd else None
        _, qd_, scd = conn.recv()
        stat["bytes_dn"] += qd_.size * 1 + scd.size * 2
        ed = mask_for(a.p, a.seed, state["call"], l, "d", T)
        y = decode(kd, torch.from_numpy(qd_), torch.from_numpy(scd), rot, ed).reshape(1, T, info.d)
        inc = (y + pdv).to(x.dtype) if pdv is not None else y.to(x.dtype)
        out = xp + inc
        _, xe = conn.recv()
        stat["diff_entries"][l][1] += int((out[0] != torch.from_numpy(xe)).sum())
        stat["hops"] += 2 * T
        stat["entries"] += 2 * T * info.d
        stat["erased_u"] += int(eu.sum())
        stat["erased_d"] += int(ed.sum())
        stat["msgs"] += 2 * T
        return out

    info.dec_cls.forward = dev_forward
    with torch.no_grad():
        for k, ids in enumerate(chosen):
            state["call"] = k + 1
            conn.send(("seq", k + 1, ids))
            t = torch.tensor(ids)[None]
            hfin = model.model(input_ids=t, use_cache=False).last_hidden_state
            conn.send(("final", hfin[0].numpy()))
            if k % 4 == 0:
                print(f"seq {k + 1}/{len(chosen)} T={len(ids)} diff so far "
                      f"{sum(u + d for u, d in stat['diff_entries'])} ({time.time() - t0:.0f} s)", flush=True)
    conn.send(("end",))
    _, qual = conn.recv()
    proc.join()
    res = dict(model=a.model, name=a.name, spec=spec, p=a.p, seed=a.seed, n_seqs=len(chosen), n_pos=n,
               device="cpu " + os.uname().machine, edge=gpu, threads=torch.get_num_threads(),
               total_diff_entries=sum(u + d for u, d in stat["diff_entries"]), **stat, quality=qual,
               run_s=time.time() - t0)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"XHW2_DONE diff entries {res['total_diff_entries']} of {stat['entries']} ; quality {qual} "
          f"({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
