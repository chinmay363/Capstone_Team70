"""
Deterministic, instant, reproducible answer scoring via SQuAD-style token
overlap F1 -- replaces LLM-as-judge as the DEFAULT scorer.

Why: two 7-9B LLM judges disagreed on the SAME 100 answers by 31 points
(55% vs 86%) with nothing to arbitrate between them, and every judge call
is a full extra LLM inference -- roughly doubling evaluation time for no
reliability gain. For short, fact-extraction answers (which is most of
EnronQA), token-F1 against the gold answer is a well-established,
model-free proxy for correctness and never disagrees with itself.

generator.Judge is still available as an opt-in (--use_llm_judge in
evaluate.py) if you want an LLM-graded number for a specific comparison
later, but this is the fast default.

is_correct() has a second exception beyond exact-match, added after
calibrate_f1_threshold.py: sweeping the F1 threshold against
locked_final.json's own accuracy_llm_judge_crosscheck data found 0.5 is
already close to the best achievable threshold (0.78 best vs 0.77 at
0.5 -- within noise). The real, STRUCTURAL problem it surfaced instead:
F1's precision term punishes a model for wrapping a short, correct gold
answer ("Bart Clark.", "December 17.", "AB 39x.") in a fuller sentence.
Several judge_correct_llm=True cases in that run scored F1 as low as
0.09-0.19 purely from a diluted precision term, with gold-token recall
already at 1.00 -- the LLM judge correctly saw the fact was present;
plain F1 didn't. See short_gold_max_tokens below.
"""

import re
import string
from collections import Counter

from baselines.enron import config


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def is_correct(
    prediction: str,
    ground_truth: str,
    f1_threshold: float = None,
    short_gold_max_tokens: int = None,
    short_gold_recall_threshold: float = None,
) -> bool:
    """Correct if:
      1) exact match after normalization, OR
      2) the gold answer is short (<= short_gold_max_tokens tokens) and
         every gold token appears in the prediction (recall >=
         short_gold_recall_threshold) -- catches a full-sentence answer
         that correctly wraps a short factual gold answer ("The phone
         number is X." vs gold "X."), which plain F1 under-scores because
         its precision term gets diluted by the wrapping words, OR
      3) token-F1 clears f1_threshold (the general case).

    Branch (2) exists because EnronQA gold answers are frequently very
    short (a date, a name, an email address) while a 7B instruct model
    tends to answer in a full sentence regardless -- see scoring.py's
    module docstring and calibrate_f1_threshold.py for the empirical case
    that motivated this. It only fires for short gold answers specifically
    to avoid the opposite failure mode (a long, mostly-overlapping-but-
    actually-wrong answer passing on recall alone).
    """
    f1_threshold = f1_threshold if f1_threshold is not None else config.F1_THRESHOLD
    short_gold_max_tokens = (
        short_gold_max_tokens
        if short_gold_max_tokens is not None
        else config.SHORT_GOLD_MAX_TOKENS
    )
    short_gold_recall_threshold = (
        short_gold_recall_threshold
        if short_gold_recall_threshold is not None
        else config.SHORT_GOLD_RECALL_THRESHOLD
    )

    if exact_match(prediction, ground_truth):
        return True

    gold_tokens = normalize_answer(ground_truth).split()
    pred_tokens = normalize_answer(prediction).split()
    if gold_tokens and pred_tokens and len(gold_tokens) <= short_gold_max_tokens:
        common = Counter(pred_tokens) & Counter(gold_tokens)
        recall = sum(common.values()) / len(gold_tokens)
        if recall >= short_gold_recall_threshold:
            return True

    return f1_score(prediction, ground_truth) >= f1_threshold


# Words that carry no answer content; ignored when isolating the key fact.
_KEY_FACT_STOP_WORDS = frozenset(
    "a an the is are was were be been of to in on at for and or with by from that this it as "
    "his her their its he she they them who what which when where how do does did according "
    "email emails mentioned mention mentions".split()
)
KEY_FACT_RECALL_THRESHOLD = 0.6


def _stem(token: str) -> str:
    # Light suffix folding so "provides"/"provide", "mentioned"/"mention" match.
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def key_fact_tokens(ground_truth: str, question: str) -> list[str]:
    """Gold-answer tokens that are not restated from the question.

    EnronQA gold answers are full sentences that echo the question ("Mike
    Bridges provides the phone number 5-4079 as a contact number in his email
    to Stephanie Panus"), so plain F1 punishes a correct short answer
    ("5-4079"). Removing the question's words leaves the fact being asked for.
    """
    asked = {_stem(token) for token in normalize_answer(question).split()}
    return [_stem(token) for token in normalize_answer(ground_truth).split() if _stem(token) not in asked and token not in _KEY_FACT_STOP_WORDS]


def is_correct_key_fact(prediction: str, ground_truth: str, question: str, threshold: float = KEY_FACT_RECALL_THRESHOLD) -> bool:
    """is_correct, or the prediction contains most of the gold's key-fact tokens."""
    if is_correct(prediction, ground_truth):
        return True
    key = key_fact_tokens(ground_truth, question)
    if not key:
        return False
    predicted = {_stem(token) for token in normalize_answer(prediction).split()}
    return sum(token in predicted for token in key) / len(key) >= threshold
