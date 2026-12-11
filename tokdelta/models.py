# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Model registry for the split forward: OLMoE-1B-7B-0924-Instruct and Granite-3.1-3B-A800M-Instruct.

INFO (set by load) gives: name, d (hidden size), n_layers, rm (residual multiplier), bos (BOS text the prompts start
with), the decoder-layer class to patch, and moe(layer, z_route, z_exp) -> MoE output before the residual multiplier.

Both models run in plain fp16. For Granite the LM head is wrapped so that lm_head(h) already includes the division by
logits_scaling (and config.logits_scaling is set to 1), so the scoring code that calls model.lm_head directly gives the
log-probabilities of the model.
"""
import torch

from . import olmoe as M
from . import prompts as P
from .common import GRANITE_WEIGHTS as GRANITE


class Info:
    def __init__(self, **kw):
        self.__dict__.update(kw)


INFO = [None]


def olmoe_moe(layer, z_route, z_exp):
    return M.moe_s1(layer.mlp, z_route, z_exp)


def granite_moe(layer, z_route, z_exp):
    block = layer.block_sparse_moe
    shape = z_exp.shape
    xr = z_route.reshape(-1, shape[-1])
    xe = z_exp.reshape(-1, shape[-1])
    idx, w, _ = block.router(xr)
    return block.experts(xe, idx, w).view(shape)


class ScaledHead(torch.nn.Module):
    def __init__(self, head, s):
        super().__init__()
        self.head, self.s = head, float(s)

    def forward(self, h):
        return self.head(h) / self.s


def load(name="olmoe"):
    if name == "olmoe":
        from transformers.models.olmoe import modeling_olmoe as mo
        tok, model = M.load()
        info = Info(name="olmoe", d=2048, n_layers=16, rm=1.0, bos="<|endoftext|>", dec_cls=mo.OlmoeDecoderLayer,
                    moe=olmoe_moe, n_exp=64, topk=8)
    elif name == "granite":
        from transformers import AutoTokenizer, GraniteMoeForCausalLM
        from transformers.models.granitemoe import modeling_granitemoe as gm
        tok = AutoTokenizer.from_pretrained(GRANITE)
        model = GraniteMoeForCausalLM.from_pretrained(GRANITE, dtype=torch.float16, attn_implementation="sdpa",
                                                      experts_implementation="eager")
        model.to("cuda")
        model.eval()
        model.requires_grad_(False)
        s = model.config.logits_scaling
        model.lm_head = ScaledHead(model.lm_head, s)
        model.config.logits_scaling = 1.0
        if hasattr(model, "logits_scaling"):
            model.logits_scaling = 1.0
        for l, layer in enumerate(model.model.layers):
            layer.block_sparse_moe.layer_idx = l
        cfg = model.config
        info = Info(name="granite", d=cfg.hidden_size, n_layers=cfg.num_hidden_layers, rm=float(cfg.residual_multiplier),
                    bos=tok.bos_token, dec_cls=gm.GraniteMoeDecoderLayer, moe=granite_moe,
                    n_exp=cfg.num_local_experts, topk=cfg.num_experts_per_tok, logits_scaling=float(s))
    else:
        raise ValueError(name)
    P.BOS = info.bos
    INFO[0] = info
    return tok, model, info


def layer_index(layer):
    return layer.self_attn.layer_idx
