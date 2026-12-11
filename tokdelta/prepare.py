# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Test selection and calibration texts (no model needed for the preparation).

    python -m tokdelta.prepare --raw RAW --out DATA

RAW holds the parquet files of the four public datasets (README): mmlu/{test,dev,validation}.parquet,
arc/{test,train}.parquet (ARC-Challenge), hellaswag/{validation,train}.parquet, gsm8k/{test,train}.parquet.
Writes selection.json (ids, calibration items, held-out flags, counts), test_<bench>.jsonl and calib_<source>.jsonl
with the raw fields the prompts need. Every random draw uses its own generator seeded with (SEED, k).
calib_sequences() encodes the calibration texts for the probes, the predictor fit and the baseline codecs.
"""
import argparse
import os

import numpy as np

from . import prompts as P
from .common import DATA, HELD_FRAC, SEED, SOURCES, read_jsonl, write_json, write_jsonl


def rows(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def gen(k):
    return np.random.default_rng([SEED, k])


def held_flags(n, k):
    h = np.zeros(n, bool)
    h[gen(k).permutation(n)[:int(round(HELD_FRAC * n))]] = True
    return h.tolist()


def mmlu(raw):
    test = rows(os.path.join(raw, "mmlu", "test.parquet"))
    dev = rows(os.path.join(raw, "mmlu", "dev.parquet"))
    val = rows(os.path.join(raw, "mmlu", "validation.parquet"))
    subjects = sorted({r["subject"] for r in test})
    n = {s: sum(r["subject"] == s for r in test) for s in subjects}
    quota = {s: 1000 * n[s] / len(test) for s in subjects}
    k = {s: int(np.floor(quota[s])) for s in subjects}
    rest = 1000 - sum(k.values())
    for s in sorted(subjects, key=lambda s: (-(quota[s] - k[s]), s))[:rest]:   # largest remainder
        k[s] += 1
    g = gen(1)
    sel = []
    for s in subjects:
        idx = np.array([i for i, r in enumerate(test) if r["subject"] == s])
        sel += sorted(g.permutation(idx)[:k[s]].tolist())
    shots = {s: [dict(question=r["question"], choices=list(r["choices"]), answer=int(r["answer"]))
                 for r in dev if r["subject"] == s] for s in subjects}
    assert all(len(v) == 5 for v in shots.values())
    tests = [dict(id=int(i), subject=test[i]["subject"], question=test[i]["question"],
                  choices=list(test[i]["choices"]), answer=int(test[i]["answer"]),
                  shots=shots[test[i]["subject"]]) for i in sel]
    g = gen(2)
    cal_idx = sorted(g.choice(len(val), 64, replace=False).tolist())
    cal = []
    for i in cal_idx:
        s = val[i]["subject"]
        others = [j for j, r in enumerate(val) if r["subject"] == s and j != i]
        pick = g.choice(others, 5, replace=False).tolist()
        cal.append(dict(id=int(i), subject=s, question=val[i]["question"], choices=list(val[i]["choices"]),
                        answer=int(val[i]["answer"]),
                        shots=[dict(question=val[j]["question"], choices=list(val[j]["choices"]),
                                    answer=int(val[j]["answer"])) for j in pick]))
    return tests, cal, dict(subjects=len(subjects), per_subject=k, test_pool=len(test), val_pool=len(val))


def arc(raw):
    test = rows(os.path.join(raw, "arc", "test.parquet"))
    train = rows(os.path.join(raw, "arc", "train.parquet"))
    pick = sorted(gen(3).choice(len(test), 500, replace=False).tolist())
    tests = [dict(id=test[i]["id"], row=int(i), question=test[i]["question"],
                  choices=dict(text=list(test[i]["choices"]["text"]), label=list(test[i]["choices"]["label"])),
                  answerKey=test[i]["answerKey"]) for i in pick]
    cpick = sorted(gen(4).choice(len(train), 1000, replace=False).tolist())
    cal = [dict(id=train[i]["id"], row=int(i), question=train[i]["question"],
                choices=dict(text=list(train[i]["choices"]["text"]), label=list(train[i]["choices"]["label"])),
                answerKey=train[i]["answerKey"]) for i in cpick]
    return tests, cal, dict(test_pool=len(test), train_pool=len(train))


def hellaswag(raw):
    val = rows(os.path.join(raw, "hellaswag", "validation.parquet"))
    train = rows(os.path.join(raw, "hellaswag", "train.parquet"))
    keep = ("activity_label", "ctx_a", "ctx_b", "endings", "label")
    pick = sorted(gen(5).choice(len(val), 500, replace=False).tolist())
    tests = [dict(id=int(val[i]["ind"]), row=int(i), **{k: val[i][k] for k in keep}) for i in pick]
    cpick = sorted(gen(6).choice(len(train), 400, replace=False).tolist())
    cal = [dict(id=int(train[i]["ind"]), row=int(i), **{k: train[i][k] for k in keep}) for i in cpick]
    for r in tests + cal:
        r["endings"] = list(r["endings"])
    return tests, cal, dict(test_pool=len(val), train_pool=len(train))


def gsm8k(raw):
    test = rows(os.path.join(raw, "gsm8k", "test.parquet"))
    train = rows(os.path.join(raw, "gsm8k", "train.parquet"))
    pick = sorted(gen(7).choice(len(test), 200, replace=False).tolist())
    tests = [dict(id=int(i), question=test[i]["question"], answer=test[i]["answer"]) for i in pick]
    cpick = sorted(gen(8).choice(len(train), 200, replace=False).tolist())
    cal = [dict(id=int(i), question=train[i]["question"], answer=train[i]["answer"]) for i in cpick]
    return tests, cal, dict(test_pool=len(test), train_pool=len(train))


def calib_sequences(tok, limit=0):
    """[(ids, source index, held)] in source order then file order."""
    out = []
    for si, src in enumerate(SOURCES):
        rows_ = read_jsonl(os.path.join(DATA, f"calib_{src}.jsonl"))
        if limit:
            rows_ = rows_[:limit]
        for r in rows_:
            if src == "mmlu":
                ids = tok.encode(P.mmlu_calib(r), add_special_tokens=False)
            elif src == "arc":
                ids = tok.encode(P.arc_calib(r), add_special_tokens=False)
            elif src == "hellaswag":
                ids = tok.encode(P.hs_calib(r), add_special_tokens=False)
            else:
                text = tok.apply_chat_template([{"role": "user", "content": P.gsm_user(r)},
                                                {"role": "assistant", "content": P.gsm_solution(r)}], tokenize=False)
                ids = tok.encode(text, add_special_tokens=False)
            out.append((ids, si, bool(r["held"])))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sel = dict(seed=SEED, test={}, calib={}, held={}, info={})
    for k, (name, fn) in enumerate([("mmlu", mmlu), ("arc", arc), ("hellaswag", hellaswag), ("gsm8k", gsm8k)]):
        tests, cal, info = fn(a.raw)
        for r, h in zip(cal, held_flags(len(cal), 10 + k)):
            r["held"] = h
        write_jsonl(os.path.join(a.out, f"test_{name}.jsonl"), tests)
        write_jsonl(os.path.join(a.out, f"calib_{name}.jsonl"), cal)
        sel["test"][name] = [r["id"] for r in tests]
        sel["calib"][name] = [r["id"] for r in cal]
        sel["held"][name] = [r["held"] for r in cal]
        sel["info"][name] = info
        if name == "mmlu":
            sel["mmlu_subject"] = {str(r["id"]): r["subject"] for r in tests}
        brief = {k2: v for k2, v in info.items() if k2 != "per_subject"}
        print(f"{name}: test {len(tests)}, calib {len(cal)} (held {sum(r['held'] for r in cal)}), {brief}")
    write_json(os.path.join(a.out, "selection.json"), sel)
    print("PREP_OK")


if __name__ == "__main__":
    main()
