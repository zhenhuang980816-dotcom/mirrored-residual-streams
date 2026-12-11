# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Prompt formats of the benchmarks and the calibration texts (lm-eval formats). Pure Python."""
import re

from .common import GSM_INSTR

BOS = "<|endoftext|>"      # set by models.load to the BOS text of the loaded model

LET = "ABCD"


# ------------------------------------------------------------------ MMLU (original format, lm-eval "mmlu")
def mmlu_q(question, choices):
    return question.strip() + "".join(f"\n{LET[i]}. {c}" for i, c in enumerate(choices)) + "\nAnswer:"


def mmlu_prompt(r):
    head = f"The following are multiple choice questions (with answers) about {r['subject'].replace('_', ' ')}.\n\n"
    body = "".join(mmlu_q(s["question"], s["choices"]) + " " + LET[s["answer"]] + "\n\n" for s in r["shots"])
    return BOS + head + body + mmlu_q(r["question"], r["choices"])


def mmlu_calib(r):
    return mmlu_prompt(r) + " " + LET[r["answer"]]


# ------------------------------------------------------------------ ARC-Challenge (lm-eval "arc_challenge")
def arc_context(r):
    return BOS + f"Question: {r['question']}\nAnswer:"


def arc_choices(r):
    return list(r["choices"]["text"])


def arc_gold(r):
    return r["choices"]["label"].index(r["answerKey"])


def arc_calib(r):
    return arc_context(r) + " " + arc_choices(r)[arc_gold(r)]


# ------------------------------------------------------------------ HellaSwag (lm-eval "hellaswag")
def hs_pre(text):
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def hs_context(r):
    ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
    return BOS + hs_pre(r["activity_label"] + ": " + ctx)


def hs_choices(r):
    return [hs_pre(e) for e in r["endings"]]


def hs_gold(r):
    return int(r["label"])


def hs_calib(r):
    return hs_context(r) + " " + hs_choices(r)[hs_gold(r)]


# ------------------------------------------------------------------ GSM8K (calibration texts only)
def gsm_user(r):
    return r["question"] + GSM_INSTR


def gsm_solution(r):
    """Reference solution as the assistant turn for calibration: calculator annotations removed, the final
    '#### N' line replaced by 'The answer is N.'."""
    body, final = r["answer"].rsplit("####", 1)
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return body + "\nThe answer is " + final.strip() + "."


# ------------------------------------------------------------------ lm-eval context/continuation encoding
def encode_pair(tok, context, continuation):
    n = len(context) - len(context.rstrip())
    if n:
        continuation = context[-n:] + continuation
        context = context[:-n]
    whole = tok.encode(context + continuation, add_special_tokens=False)
    ctx = tok.encode(context, add_special_tokens=False)
    return ctx, whole[len(ctx):]

