# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""V100 timings used by the latency model (microseconds per call).

    python -m tokdelta.timing coding --model olmoe --pred pred.pt --out RUNS/timing.json
    python -m tokdelta.timing layers --out RUNS/timing_layers.json

coding: for n = 1 (one decoding step) and n = 512 (a prompt) tokens, the integer predictor of predictor.py, the group
quantizer G4 and the rotated quantizer H4 of quant.py (each call quantizes and reconstructs).
layers: the computation of one OLMoE layer in plain fp16 with the weights of layer 0: for one decoding step the
attention with 512 cached positions, the router of one token and one expert FFN with one token; for a 512-token prompt
the attention prefill, the router of 512 tokens and one expert FFN with 64 tokens (512 tokens x 8 of 64 experts). The functional versions follow the operation order of transformers and are checked against the modules.
Each item is timed eagerly (20 warm-up calls, then CUDA events over 200 back-to-back calls) and as a CUDA graph (one
call captured, replayed 200 times), 3 repetitions, median.
"""
import argparse
import statistics
import time

import torch
import torch.nn.functional as F

from .common import D, TOPK, write_json

DIMS = {"olmoe": 2048, "granite": 1536}
H, HD = 16, 128


def t_eager(fn, warm=20, rep=200, outer=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    res = []
    for _ in range(outer):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(rep):
            fn()
        e.record()
        torch.cuda.synchronize()
        res.append(s.elapsed_time(e) / rep * 1000.0)
    return statistics.median(res)


def t_graph(fn, rep=200, outer=3):
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(st)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return t_eager(g.replay, warm=5, rep=rep, outer=outer)


# ----------------------------------------------------------------------------------------------- coding steps
def coding(a):
    from . import predictor as PR
    from . import quant as Qz
    dev = torch.device("cuda")
    d = DIMS[a.model]
    pu, pd = PR.load(a.pred, dev)
    R = Qz.hadamard(d, device=dev)
    qG, qH = Qz.Quant("G", 4), Qz.Quant("H", 4, R=R)
    torch.manual_seed(0)
    out = dict(model=a.model, d=d, gpu=torch.cuda.get_device_name(0), unit="us per message")
    for n in (1, 512):
        x = torch.randn(n, d, device=dev, dtype=torch.float16)
        for nm, fn in (("pred_up", lambda: pu[0](x)), ("pred_dn", lambda: pd[0](x)), ("quant_G4", lambda: qG(x)),
                       ("quant_H4", lambda: qH(x))):
            out[f"{nm}_n{n}"] = dict(eager=t_eager(fn), graph=t_graph(fn))
            print(nm, n, out[f"{nm}_n{n}"], flush=True)
    write_json(a.out, out)


# ----------------------------------------------------------------------------------------------- layer computation
def rms(norm, x):  # transformers OlmoeRMSNorm
    v = x.to(torch.float32)
    v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
    return norm.weight * v.to(x.dtype)


def rope(q, k, cos, sin):
    def rot(x):
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), dim=-1)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return q * cos + rot(q) * sin, k * cos + rot(k) * sin


def qkv(layer, h, cos, sin):
    at = layer.self_attn
    x = rms(layer.input_layernorm, h)
    B, T, _ = x.shape
    q = rms(at.q_norm, at.q_proj(x)).view(B, T, H, HD).transpose(1, 2)
    k = rms(at.k_norm, at.k_proj(x)).view(B, T, H, HD).transpose(1, 2)
    v = at.v_proj(x).view(B, T, H, HD).transpose(1, 2)
    q, k = rope(q, k, cos, sin)
    return q, k, v


def attn_prefill(layer, h, cos, sin):
    q, k, v = qkv(layer, h, cos, sin)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=layer.self_attn.scaling)
    B, T = h.shape[:2]
    return layer.self_attn.o_proj(o.transpose(1, 2).reshape(B, T, D))


def make_decode(layer, B, L, cos, sin, dev):
    """Static-buffer decode step: K/V of L cached positions plus the new token written into slot L."""
    kb = torch.randn(B, H, L + 1, HD, device=dev, dtype=torch.float16)
    vb = torch.randn(B, H, L + 1, HD, device=dev, dtype=torch.float16)
    h = torch.randn(B, 1, D, device=dev, dtype=torch.float16)
    c, s = cos[:, L:L + 1].expand(B, 1, HD).contiguous(), sin[:, L:L + 1].expand(B, 1, HD).contiguous()

    def step():
        q, k, v = qkv(layer, h, c, s)
        kb[:, :, L:L + 1].copy_(k)
        vb[:, :, L:L + 1].copy_(v)
        o = F.scaled_dot_product_attention(q, kb, vb, scale=layer.self_attn.scaling)
        return layer.self_attn.o_proj(o.transpose(1, 2).reshape(B, 1, D))
    return step, (kb, vb, h, c, s)


def gate_fn(layer, h):
    x = rms(layer.post_attention_layernorm, h)
    lg = F.linear(x, layer.mlp.gate.weight)
    pr = torch.softmax(lg, dim=-1, dtype=torch.float)
    w, i = torch.topk(pr, TOPK, dim=-1)
    return w.to(lg.dtype), i


def ffn_fn(ex, e, x):
    g, u = F.linear(x, ex.gate_up_proj[e]).chunk(2, dim=-1)
    return F.linear(ex.act_fn(g) * u, ex.down_proj[e])


@torch.no_grad()
def layers(a):
    from . import olmoe as M
    from .prepare import calib_sequences
    t0 = time.time()
    tok, model = M.load()
    dev = model.model.embed_tokens.weight.device
    layer = model.model.layers[0]
    ex = layer.mlp.experts
    res = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, unit="microseconds per call", items=[],
               checks={})

    def add(name, fn, **kw):
        r = dict(name=name, eager_us=t_eager(fn), graph_us=t_graph(fn), **kw)
        res["items"].append(r)
        print(r, flush=True)

    # real hidden states: the input of layer 0 and the MoE input of layer 0 from calibration texts
    seqs = calib_sequences(tok, 8)
    ids = [t for s in seqs if s[1] == 0 for t in s[0]][:4096]
    x_in = model.model.embed_tokens(torch.tensor([ids], device=dev))
    T0 = x_in.shape[1]
    pos = torch.arange(T0 + 2049, device=dev)[None]
    cos_all, sin_all = model.model.rotary_emb(x_in, pos)
    cap = {}

    def keep(mod, inp):
        cap.setdefault(0, inp[0].reshape(-1, D).clone())
    hook = layer.mlp.register_forward_pre_hook(keep)
    model.model(inputs_embeds=x_in, use_cache=False)
    hook.remove()
    moe_in = cap[0][:4096]
    h512 = x_in[:, :512]
    ref = layer.self_attn(hidden_states=layer.input_layernorm(h512),
                          position_embeddings=(cos_all[:, :512], sin_all[:, :512]), attention_mask=None)[0]
    res["checks"]["attn_prefill_vs_module_maxabs"] = float((ref - attn_prefill(layer, h512, cos_all[:, :512],
                                                                               sin_all[:, :512])).abs().max())
    _, gi = gate_fn(layer, x_in[:, :64].reshape(64, D))
    _, _, i2 = layer.mlp.gate(layer.post_attention_layernorm(x_in[:, :64]).reshape(64, D))
    res["checks"]["gate_index_equal"] = bool(torch.equal(gi, i2))
    xe = moe_in[:64]
    res["checks"]["ffn_vs_expert_ffn_maxabs"] = float((ffn_fn(ex, 3, xe) - M.expert_ffn(ex, 3, xe)).abs().max())
    print(res["checks"], flush=True)
    step, _ = make_decode(layer, 1, 512, cos_all, sin_all, dev)
    add("attention decode", step, B=1, kv_len=512)
    c, s = cos_all[:, :512].contiguous(), sin_all[:, :512].contiguous()
    add("attention prefill 512", lambda: attn_prefill(layer, h512, c, s), B=1)
    for n in (1, 512):
        hn = x_in[0, :n].contiguous()
        add("gate", lambda hn=hn: gate_fn(layer, hn), n_tokens=n)
    for n in (1, 64):
        xn = moe_in[:n].contiguous()
        add("expert FFN (one expert)", lambda xn=xn: ffn_fn(ex, 3, xn), n_tokens=n)
    res["seconds"] = time.time() - t0
    write_json(a.out, res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("coding", "layers"))
    ap.add_argument("--model", default="olmoe")
    ap.add_argument("--pred", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    coding(a) if a.what == "coding" else layers(a)
    print(f"TIMING_DONE {a.what}", flush=True)


if __name__ == "__main__":
    main()
