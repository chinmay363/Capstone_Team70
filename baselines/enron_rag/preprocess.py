"""
EnronQA emails are already deduplicated and quality-filtered by the dataset
authors (minhash + Gopher filters + NSFW/toxicity filters -- see the paper
§3.1), so this stays intentionally light: just whitespace/control-character
normalization. Do NOT strip sender/subject/date lines -- many gold QA pairs
depend on them (e.g. "who forwarded this and when").

Retrieval unit = whole email, matching the paper's setup (they retrieve
documents, not sub-passage chunks). If later you find very long emails
hurting embedding quality, add chunking here -- but keep a doc_id -> chunk_ids
map so retrieval can still resolve back to the parent email for ABE/access
control purposes.
"""

import re


def clean_email_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_documents(documents: list[dict]) -> list[dict]:
    cleaned = []
    for doc in documents:
        text = clean_email_text(doc["text"])
        if not text:
            continue
        cleaned.append({**doc, "text": text})
    return cleaned
