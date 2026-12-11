# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""OLMoE-1B-7B-0924-Instruct in fp16: loading, the MoE forward, the prefill helpers, and the decoder forward of the
memoryless baselines per-channel int and PCA + PQ (static codecs on the residual stream x'_l and the MoE increment).

- The MoE block forward is replaced by moe_forward: the same operations in the same order as transformers 5.19
  OlmoeSparseMoeBlock + OlmoeExperts (eager), i.e., router, then per hit expert gather, gate_up linear, SiLU product,
  down linear, routing weight, index_add. The logits are bitwise identical to the library forward.
- moe_s1 runs the router on one input and the experts on another (router on the device, experts at the edge server).
"""
import torch
import torch.nn.functional as F

from .common import MAX_BATCH, OLMOE_WEIGHTS, PAD_ID, TOK_BUDGET

_ORIG = {}


class Ctx:
    def __init__(self):
        self.valid = None      # bool (N,) for the current forward (prefill with padding), or None
        self.s1 = None         # S1 state or None


CTX = Ctx()


# ------------------------------------------------------------------ the MoE forward
def moe_forward(self, hidden_states):
    B, T, Dm = hidden_states.shape
    x = hidden_states.view(-1, Dm)
    _, w, sel = self.gate(x)
    ex = self.experts
    final = torch.zeros(x.shape, dtype=x.dtype, device=x.device)
    mask = F.one_hot(sel, num_classes=ex.num_experts + 1).permute(2, 1, 0)
    hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero().flatten().tolist()
    for e in hit:
        if e == ex.num_experts:
            continue
        pos, tok = torch.where(mask[e])
        cur = x[tok]
        gate, up = F.linear(cur, ex.gate_up_proj[e]).chunk(2, dim=-1)
        h = ex.act_fn(gate) * up
        y = F.linear(h, ex.down_proj[e])
        y = y * w[tok, pos, None]
        final.index_add_(0, tok, y.to(final.dtype))
    return final.view(B, T, Dm)


def expert_ffn(ex, e, x):
    """Output of expert e for inputs x (n, D) exactly as in moe_forward (no routing weight)."""
    gate, up = F.linear(x, ex.gate_up_proj[e]).chunk(2, dim=-1)
    return F.linear(ex.act_fn(gate) * up, ex.down_proj[e])


def patch_moe(on=True):
    from transformers.models.olmoe import modeling_olmoe as mo
    _ORIG.setdefault("moe", mo.OlmoeSparseMoeBlock.forward)
    mo.OlmoeSparseMoeBlock.forward = moe_forward if on else _ORIG["moe"]


# ------------------------------------------------------------------ loading
def load(dtype=torch.float16, device="cuda"):
    from transformers import AutoTokenizer, OlmoeForCausalLM
    tok = AutoTokenizer.from_pretrained(OLMOE_WEIGHTS)
    model = OlmoeForCausalLM.from_pretrained(OLMOE_WEIGHTS, dtype=dtype, attn_implementation="sdpa",
                                             experts_implementation="eager")
    if device == "cuda":
        model.to("cuda")
    model.eval()
    model.requires_grad_(False)
    for l, layer in enumerate(model.model.layers):
        layer.mlp.layer_idx = l
    patch_moe(True)
    return tok, model


# ------------------------------------------------------------------ batching and forward helpers
def batches(lengths, budget=TOK_BUDGET, max_b=MAX_BATCH):
    """Index batches over items sorted by length (stable), padded size B * Tmax <= budget, B <= max_b."""
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    out, cur, tmax = [], [], 0
    for i in order:
        t = max(tmax, lengths[i])
        if cur and ((len(cur) + 1) * t > budget or len(cur) >= max_b):
            out.append(cur)
            cur, t = [], lengths[i]
        cur.append(i)
        tmax = t
    if cur:
        out.append(cur)
    return out


def pad_right(seqs, dev):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), PAD_ID, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, :len(s)] = torch.tensor(s)
        att[b, :len(s)] = 1
    return ids.to(dev), att.to(dev)


@torch.no_grad()
def hidden_last(model, ids, att):
    """Final hidden states (B, T, D) of a right-padded batch; CTX.valid is set to the real tokens."""
    CTX.valid = att.reshape(-1).bool()
    try:
        return model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
    finally:
        CTX.valid = None


@torch.no_grad()
def logprobs_at(model, h, rows, cols, targets=None):
    """log-softmax (float32) of the logits at positions (rows, cols); gathered at targets if given."""
    lg = model.lm_head(h[rows, cols]).float()
    lp = torch.log_softmax(lg, -1)
    if targets is None:
        return lp
    return lp.gather(1, targets[:, None])[:, 0]


# ------------------------------------------------------------------ attention-expert split with static codecs
class S1:
    """Per-forward state of the decoder forward with static codecs. scheme: 'plain' (uncoded) or 'M' (memoryless: the
    edge server receives qup[l](x'_l) and normalizes it; the device routes on the exact x'_l). qdown: list over layers
    of downlink codecs for m_l (None = fp16). capture: callable(l, xp, a, m) (calibration)."""

    def __init__(self, scheme="plain", qup=None, qdown=None, capture=None):
        self.scheme, self.qup, self.qdown, self.capture = scheme, qup, qdown, capture


def moe_s1(block, x_route, x_exp):
    """Router on x_route (device), experts on x_exp (edge server), weighted sum; the arithmetic of moe_forward.
    Inputs (B, T, D) or (N, D); the output has the shape of x_exp."""
    shape = x_exp.shape
    x_route = x_route.reshape(-1, shape[-1])
    x_exp = x_exp.reshape(-1, shape[-1])
    ex = block.experts
    _, w, sel = block.gate(x_route)
    final = torch.zeros(x_exp.shape, dtype=x_exp.dtype, device=x_exp.device)
    mask = F.one_hot(sel, num_classes=ex.num_experts + 1).permute(2, 1, 0)
    hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero().flatten().tolist()
    for e in hit:
        if e == ex.num_experts:
            continue
        pos, tok = torch.where(mask[e])
        y = expert_ffn(ex, e, x_exp[tok])
        y = y * w[tok, pos, None]
        final.index_add_(0, tok, y.to(final.dtype))
    return final.view(shape)


def _q(f, t):
    """Apply a vector codec (which expects (n, D)) to a (B, T, D) tensor; float32 result in t's shape."""
    return f(t.reshape(-1, t.shape[-1])).reshape(t.shape)


def _dec_forward_s1(self, hidden_states, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False,
                    position_embeddings=None, **kwargs):
    S = CTX.s1
    l = self.mlp.layer_idx
    x = hidden_states
    h = self.input_layernorm(x)
    a, _ = self.self_attn(hidden_states=h, attention_mask=attention_mask, position_ids=position_ids,
                          past_key_values=past_key_values, use_cache=use_cache,
                          position_embeddings=position_embeddings, **kwargs)
    post = self.post_attention_layernorm
    xp = x + a
    if S.scheme == "M":                                        # memoryless: the edge server sees Q(x')
        x_route, x_exp = post(xp), post(_q(S.qup[l], xp).to(xp.dtype))
    else:
        x_route = x_exp = post(xp)
    m = moe_s1(self.mlp, x_route, x_exp)
    if S.qdown is not None:
        m = _q(S.qdown[l], m).to(m.dtype)
    if S.capture is not None:
        S.capture(l, xp, a, m)
    return xp + m


def set_s1(model, state):
    """Activate an S1 state (None restores the library decoder forward)."""
    from transformers.models.olmoe import modeling_olmoe as mo
    _ORIG.setdefault("dec", mo.OlmoeDecoderLayer.forward)
    CTX.s1 = state
    mo.OlmoeDecoderLayer.forward = _dec_forward_s1 if state is not None else _ORIG["dec"]
