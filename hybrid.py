
import math
import unicodedata

from ragp1 import embed_text

POOL = 20        # candidates taken from each search before merging
RRF_C = 60       # standard constant for reciprocal rank fusion
MIN_CHARS = 30   # chunks shorter than this (blank pages) are ignored
K1 = 1.5         # keyword scoring: how fast repeated words stop adding score
B = 0.75         # keyword scoring: how much long chunks are penalized

STOPWORDS = ["the", "a", "an", "of", "and", "or", "in", "on", "to", "for", "is",
             "are", "was", "were", "what", "which", "who", "how", "does", "do",
             "did", "that", "this", "with", "by", "at", "as", "it", "its", "be",
             "from", "than", "then", "there", "their", "when", "where", "why"]

_indexes = {}    # one keyword index per collection, built the first time it is needed


# tokenize: lowercases text and splits it into words made of letters and digits
def tokenize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    words = []
    word = ""
    for ch in text:
        if ch.isalnum():
            word += ch
        else:
            if word != "":
                words.append(word)
                word = ""
    if word != "":
        words.append(word)
    return words


# build_index: reads every chunk from Chroma and counts the words in each one
def build_index(collection):
    res = collection.get(include=["documents", "metadatas"])
    chunks = []
    counts = []
    lengths = []
    doc_freq = {}

    for i in range(len(res["documents"])):
        text = res["documents"][i]
        if len(text.strip()) < MIN_CHARS:
            continue

        tokens = tokenize(text)
        word_counts = {}
        for t in tokens:
            word_counts[t] = word_counts.get(t, 0) + 1
        for t in word_counts:
            doc_freq[t] = doc_freq.get(t, 0) + 1

        chunks.append({"text": text,
                       "source": res["metadatas"][i]["source"],
                       "page": res["metadatas"][i]["page"]})
        counts.append(word_counts)
        lengths.append(len(tokens))

    total = 0
    for n in lengths:
        total += n
    avg_len = total / max(len(lengths), 1)

    return {"chunks": chunks, "counts": counts, "lengths": lengths,
            "df": doc_freq, "avg_len": avg_len, "n": len(chunks)}


# get_index: returns the keyword index for a collection, building it once
def get_index(collection):
    key = id(collection)
    if key not in _indexes:
        _indexes[key] = build_index(collection)
    return _indexes[key]


# keyword_search: ranks chunks by how many rare query words they contain (BM25 scoring)
def keyword_search(index, query, n):
    words = []
    for w in tokenize(query):
        if w not in STOPWORDS and w not in words:
            words.append(w)

    scores = []
    for i in range(index["n"]):
        word_counts = index["counts"][i]
        length = index["lengths"][i]
        score = 0
        for w in words:
            if w not in word_counts:
                continue
            df = index["df"][w]
            idf = math.log(1 + (index["n"] - df + 0.5) / (df + 0.5))
            tf = word_counts[w]
            score += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * length / index["avg_len"]))
        if score > 0:
            scores.append((score, i))

    scores.sort(reverse = True)
    results = []
    for j in range(min(n, len(scores))):
        results.append(index["chunks"][scores[j][1]])
    return results


# vector_search: finds the n closest chunks by meaning, skipping blank ones
def vector_search(collection, query, n):
    q = embed_text(query)
    res = collection.query(query_embeddings = [q], n_results = n)

    results = []
    for j in range(len(res["documents"][0])):
        text = res["documents"][0][j]
        if len(text.strip()) < MIN_CHARS:
            continue
        results.append({"text": text,
                        "source": res["metadatas"][0][j]["source"],
                        "page": res["metadatas"][0][j]["page"]})
    return results


# chunk_key: a short id for a chunk so the two rankings can be matched up
def chunk_key(c):
    return c["source"] + "|" + str(c["page"]) + "|" + c["text"][:80]


# hybrid_search: merges the vector and keyword rankings (reciprocal rank fusion) and returns the top k
def hybrid_search(collection, question, k):
    index = get_index(collection)
    vec = vector_search(collection, question, POOL)
    key = keyword_search(index, question, POOL)

    scores = {}
    by_key = {}
    for rank in range(len(vec)):
        kk = chunk_key(vec[rank])
        by_key[kk] = vec[rank]
        scores[kk] = scores.get(kk, 0) + 1 / (RRF_C + rank)
    for rank in range(len(key)):
        kk = chunk_key(key[rank])
        by_key[kk] = key[rank]
        scores[kk] = scores.get(kk, 0) + 1 / (RRF_C + rank)

    ranked = []
    for kk in scores:
        ranked.append((scores[kk], kk))
    ranked.sort(reverse = True)

    results = []
    for j in range(min(k, len(ranked))):
        results.append(by_key[ranked[j][1]])
    return results