# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Paths, constants and bit accounting (no torch here).

Split: the attention-expert split. The device runs the embedding, the attention layers with their KV cache, the norms
and the LM head; the edge server runs the routers and all routed experts. Per token and layer the uplink carries one
message and the downlink carries one message.

Splits
- mirror (TokDelta): device and edge server keep the same residual stream. The uplink sends the coded innovation of
  the attention increment a_l, the downlink the coded innovation of the MoE increment m_l; both ends add the same
  prediction and message to their copies. The edge server routes on its own copy and needs the token id once per token
  (16 bits) for the embedding.
- memoryless: the uplink sends Q(z_l) with z_l = LN(x'_l) (the expert input) plus the routing computed on the device
  from the exact z_l (8 indices x 6 bits + 8 fp16 weights = 176 bits); the device keeps the exact x'_l; the downlink
  sends Q(m_l) and the device continues from x'_l + Q(m_l).

Directories (environment variables, relative defaults under ./work):
  TOKDELTA_WEIGHTS  model folders OLMoE-1B-7B-0924-Instruct and granite-3.1-3b-a800m-instruct
  TOKDELTA_RAW      benchmark parquet files (see README)
  TOKDELTA_DATA     prepared benchmark items (prepare.py)
  TOKDELTA_RUNS     all outputs of the runs
"""
import json
import os

WORK = os.environ.get("TOKDELTA_WORK", os.path.join(os.getcwd(), "work"))
WEIGHTS_ROOT = os.environ.get("TOKDELTA_WEIGHTS", os.path.join(WORK, "weights"))
RAW = os.environ.get("TOKDELTA_RAW", os.path.join(WORK, "raw"))
DATA = os.environ.get("TOKDELTA_DATA", os.path.join(WORK, "data"))
RUNS = os.environ.get("TOKDELTA_RUNS", os.path.join(WORK, "runs"))
OLMOE_WEIGHTS = os.path.join(WEIGHTS_ROOT, "OLMoE-1B-7B-0924-Instruct")
GRANITE_WEIGHTS = os.path.join(WEIGHTS_ROOT, "granite-3.1-3b-a800m-instruct")

SEED = 20261108
D = 2048                     # hidden size of OLMoE
INTER = 1024                 # expert intermediate size of OLMoE
N_LAYERS = 16
N_EXP = 64
TOPK = 8
GROUP = 128
BITS = (2, 3, 4, 5, 6, 8)
FP16_BITS = 16 * D
ROUTE_BITS = 8 * 6 + 8 * 16
TOKEN_ID_BITS = 16
SOURCES = ("mmlu", "arc", "hellaswag", "gsm8k")      # calibration sources
BENCHES = ("mmlu", "arc", "hellaswag")               # test benchmarks
HELD_FRAC = 0.2
EOS_ID = 50279
PAD_ID = 1
TOK_BUDGET = 16384           # padded tokens per prefill batch
MAX_BATCH = 64
GSM_INSTR = '\nSolve this step by step. At the end, write "The answer is" followed by the final number.'

# baselines per-channel int and PCA + PQ
UBITS = (2, 3, 4, 6, 8)
RATES = (64, 128, 256, 512, 1024)
C_GRID = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0)


def cand_d(rate, cap):
    """Candidate numbers of principal components for a PQ rate: d in {4m, 8m, 16m, 32m}, d <= cap, m = rate / 8."""
    m = rate // 8
    return [m * s for s in (4, 8, 16, 32) if m * s <= cap]


def baseline_bits(fam):
    """Bits of one message of a baseline family: 'u<b>' per-channel int (no scales), 'pq<R>' PCA + PQ."""
    return D * int(fam[1:]) if fam[0] == "u" else int(fam[2:])


def msg_bits(b, group=GROUP, d=D):
    """Bits of one d-dim message quantized with b bits per entry and one fp16 scale per group; b = 16 means fp16.
    b may be a mode string such as 'G4', 'H3', 'PH5' (the mode does not change the bits)."""
    if isinstance(b, str):
        b = int(b.lstrip("PGHX"))
    if b is None or b >= 16:
        return 16 * d
    return d * b + (d // group) * 16


def config_bits(scheme, bu, bd, d=D):
    """Per token: (uplink bits summed over layers, downlink bits summed over layers, side bits per token).
    bu, bd: lists over layers of bit widths (16 or None = fp16)."""
    up = sum(msg_bits(b, d=d) for b in bu)
    dn = sum(msg_bits(b, d=d) for b in bd)
    side = TOKEN_ID_BITS if scheme == "mirror" else ROUTE_BITS * len(bu)
    return up, dn, side


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def write_json(path, obj):
    tmp = path + ".part"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def read_jsonl(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path, rows):
    tmp = path + ".part"
    with open(tmp, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    os.replace(tmp, path)
