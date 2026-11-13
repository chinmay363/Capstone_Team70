"""
Thin wrapper around a local Ollama model for answer generation.

This is the non-private Enron control: it sends its plaintext prompt to the
locally configured Ollama service and returns that provider's response. HP-RAG
output privacy is implemented only in the separate ``hp_rag`` runtime.

Latency note: locked_final.json showed generation averaging 5.85s of a
6.49s total (retrieval was ~0.6s) -- generation is the bottleneck, not
retrieval/HE/DP overhead. Generator now bounds two things that were
previously uncapped: output length (config.GEN_NUM_PREDICT) and per-doc
context length fed into the prompt (config.GEN_MAX_CHARS_PER_DOC). Neither
has been validated against a real run yet -- treat the config values as
starting points to sweep, not final numbers.
"""

import json
import os

from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from baselines.enron import config

# Answer-style instruction shared by E0 and E4/E5 (kept identical in
# baselines/enron/generator.py and hp_rag/generation/ollama.py so the stages
# differ only by privacy). Select with HP_RAG_EVAL_ANSWER_STYLE; "concise" is
# the v7 setting.
ANSWER_STYLE_INSTRUCTIONS = {
    "concise": "Answer in a single, concise sentence.",
    "complete": (
        "Answer in one complete sentence that states every specific detail the question asks for "
        "(such as names, dates, times, amounts and reasons)."
    ),
}


def answer_style_instruction() -> str:
    style = os.environ.get("HP_RAG_EVAL_ANSWER_STYLE", "concise").strip().lower() or "concise"
    if style not in ANSWER_STYLE_INSTRUCTIONS:
        raise ValueError(f"HP_RAG_EVAL_ANSWER_STYLE must be one of {sorted(ANSWER_STYLE_INSTRUCTIONS)}.")
    return ANSWER_STYLE_INSTRUCTIONS[style]


# Mirrors the paper's "QA With Email Prompt" (Appendix B.5) fairly closely,
# but adapted for multi-document context since we retrieve top-k emails.
ANSWER_PROMPT = PromptTemplate(
    template="""You are answering a question using only the provided emails as context.
If the answer is not contained in the context, say "I don't know."
""" + answer_style_instruction() + """

Context (retrieved emails):
{context}

Question: {question}
Answer:""",
    input_variables=["context", "question"],
)

# Reframed from "does this match" to "does this CONTRADICT" -- a narrower,
# more objective question that's less prone to the over-strict false-negative
# pattern we found (flagging harmless paraphrases/added detail as wrong).
# Few-shot examples below are pulled directly from real failure cases found
# during manual audit -- not synthetic, so they target the exact behavior
# that was going wrong.
JUDGE_PROMPT = PromptTemplate(
    template="""You are checking whether a student's answer CONTRADICTS a gold reference
answer. Do NOT penalize different wording, extra detail, hedging language, or a fuller
sentence -- only flag it as incorrect if the student's answer states a DIFFERENT or
CONFLICTING specific fact (a different name, number, date, or claim) than the gold answer,
or omits the key fact the question asks for entirely.

Example 1:
Gold Answer: The phone number is (713) 651-0551.
Student Answer: The phone number of the Houston Energy Association is (713) 651-0551.
This does NOT contradict the gold answer -- same fact, more context.
{{"reasoning": "same phone number, just more context", "correct": true}}

Example 2:
Gold Answer: Platt's Crude Oil Marketwire.
Student Answer: Platt's Oilgram Price Report.
This DOES contradict the gold answer -- different publication name.
{{"reasoning": "different publication name, factually conflicting", "correct": false}}

Example 3:
Gold Answer: Brent Hendry is out of the office due to contractor construction issues at his home.
Student Answer: Brent Hendry might not be in the morning because of contractor construction issues at his home.
This does NOT contradict the gold answer -- same underlying fact, different phrasing/certainty.
{{"reasoning": "same reason given, just hedged wording", "correct": true}}

Now judge this pair the same way.

Question: {question}
Gold Answer: {gold_answer}
Student Answer: {model_answer}

Respond with ONLY a JSON object, nothing else, in exactly this format:
{{"reasoning": "<one brief sentence>", "correct": true or false}}""",
    input_variables=["question", "gold_answer", "model_answer"],
)


def _truncate(text: str, max_chars: int | None) -> str:
    """Truncates a single document's text before it enters the generation
    prompt. Reranking (reranker.py) and retrieval still see the FULL text
    -- this only bounds what gets fed to the (latency-critical) generator,
    since long quoted-reply chains add prompt tokens with no benefit for
    short factual QA."""
    if max_chars is None or len(text) <= max_chars:
        return text
    return text[:max_chars] + " […truncated…]"


class Generator:
    def __init__(self, model_name: str = None, temperature: float = None):
        self.llm = ChatOllama(
            model=model_name or config.LLM_MODEL,
            temperature=temperature if temperature is not None else config.LLM_TEMPERATURE,
            num_predict=config.GEN_NUM_PREDICT,
            num_ctx=config.GEN_NUM_CTX,
        )
        self.chain = ANSWER_PROMPT | self.llm | StrOutputParser()

    def answer(self, question: str, context_docs: list[dict]) -> str:
        context = "\n\n".join(
            f"[Email from user={d['user_id']} | doc_id={d['doc_id']}]\n"
            f"{_truncate(d['text'], config.GEN_MAX_CHARS_PER_DOC)}"
            for d in context_docs
        )
        if not context.strip():
            return "I don't know."
        return self.chain.invoke({"question": question, "context": context}).strip()


class Judge:
    def __init__(self, model_name: str = None):
        self.llm = ChatOllama(
            model=model_name or config.JUDGE_MODEL,
            temperature=0,
            format="json",  # constrains decoding to valid JSON regardless of
                              # model family -- this is the actual fix, not
                              # just a prompt request
        )
        self.chain = JUDGE_PROMPT | self.llm | StrOutputParser()

    def is_correct(self, question: str, gold_answer: str, model_answer: str) -> bool:
        raw = self.chain.invoke({
            "question": question,
            "gold_answer": gold_answer,
            "model_answer": model_answer,
        }).strip()

        try:
            data = json.loads(raw)
            return bool(data.get("correct", False))
        except (json.JSONDecodeError, AttributeError):
            # Even with format="json" enforced, treat unparseable output as
            # a visible failure, not a silent one -- old regex-based
            # fail-closed defaults are exactly what hid the gemma2:9b bug.
            print(f"WARNING: judge output wasn't valid JSON, treating as "
                  f"INCORRECT. Raw output: {raw[:200]!r}")
            return False
