"""
Detects near-duplicate emails across the corpus (the same message often
appears under multiple paths -- sender's Sent Items, recipient's Inbox,
repeated forwards with quoted history) using MinHash + LSH, and produces a
doc_id -> canonical content_id mapping.

Why this exists: retrieval "recall" measured as strict doc_id equality
undercounts real retrieval success whenever a near-duplicate copy of the
gold email exists under a different doc_id and gets retrieved instead.
Confirmed on qwen7b's results: several "missed" queries had model answers
that were exact-string matches to the gold answer (specific phone numbers,
email addresses) -- not plausible as a guess, only explainable by the
model having retrieved a duplicate copy of the actual source email.

evaluate.py compares on content_id, not doc_id, once this has been run.
"""

import json
import re

from datasketch import MinHash, MinHashLSH

from baselines.enron_rag import config

NUM_PERM = 128
LSH_THRESHOLD = 0.7   # Jaccard similarity threshold to consider "same content"
SHINGLE_K = 8          # words per shingle


def normalize(text: str) -> str:
    # Strip the one line guaranteed to differ between duplicate copies of
    # the same message (the per-copy file path) -- everything else
    # (subject, body, even most headers) is fair game for matching.
    return re.sub(r"^File:.*$", "", text, flags=re.MULTILINE)


def shingles(text: str, k: int = SHINGLE_K):
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < k:
        yield " ".join(words)
        return
    for i in range(len(words) - k + 1):
        yield " ".join(words[i:i + k])


def build_minhash(text: str) -> MinHash:
    m = MinHash(num_perm=NUM_PERM)
    for sh in shingles(normalize(text)):
        m.update(sh.encode("utf8"))
    return m


def build_content_clusters():
    with open(config.METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    print(f"Building MinHash signatures for {len(metadata)} documents...")
    lsh = MinHashLSH(threshold=LSH_THRESHOLD, num_perm=NUM_PERM)
    minhashes = {}
    for i, item in enumerate(metadata):
        mh = build_minhash(item["text"])
        minhashes[item["doc_id"]] = mh
        lsh.insert(item["doc_id"], mh)
        if (i + 1) % 10000 == 0:
            print(f"  ...{i + 1}/{len(metadata)}")

    print("Querying LSH and clustering near-duplicates (union-find)...")
    parent = {doc_id: doc_id for doc_id in minhashes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            parent[rb] = ra

    for doc_id, mh in minhashes.items():
        for match in lsh.query(mh):
            if match != doc_id:
                union(doc_id, match)

    content_id_map = {doc_id: find(doc_id) for doc_id in minhashes}

    clusters = {}
    for doc_id, cid in content_id_map.items():
        clusters.setdefault(cid, []).append(doc_id)
    dup_clusters = {cid: members for cid, members in clusters.items() if len(members) > 1}

    with open(config.CONTENT_CLUSTERS_PATH, "w", encoding="utf-8") as f:
        json.dump(content_id_map, f, ensure_ascii=False, indent=2)

    print(f"\nDocuments: {len(content_id_map)}")
    print(f"Duplicate clusters (size > 1): {len(dup_clusters)}")
    print(f"Documents inside a duplicate cluster: "
          f"{sum(len(m) for m in dup_clusters.values())}")
    print(f"Saved content_id map -> {config.CONTENT_CLUSTERS_PATH}")


if __name__ == "__main__":
    import os

    if not os.path.exists(config.METADATA_PATH):
        raise FileNotFoundError(
            f"{config.METADATA_PATH} not found. Run embed_index.py first."
        )
    build_content_clusters()
