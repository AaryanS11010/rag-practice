# LEGACY: earlier draft of Project 3. extract.py is the current version.
# Its cleaning and metadata-filter experiments have no recorded, checked results.

"""
PROJECT 3: Data extraction + cleaner retrieval (fully local, Ollama)

Needs: pip install pydantic     (ollama, chromadb, pymupdf already installed)
Keep ragFull.py (your Project 1 file) in the same folder.

What it does:
  1. Extracts structured info (title, authors, date, findings) from each PDF
     into a Pydantic schema, with validation and retries -> extracted.json
  2. Cleans the page text and chunks on sentence boundaries, tagging every
     chunk with metadata (source, page, title)
  3. Compares retrieval on your TESTS list:
       A  raw text, fixed-size chunks (your Project 1 baseline)
       B  clean text + sentence chunks + title in the embedding
       C  B + hybrid search (keyword + vector, merged with rank fusion)
       D  B + metadata filter (the LLM picks the paper first)

Run:  python extract_rag.py
If you change the extraction or cleaning, delete embeddings_clean.json first.
"""
import os
import re
import json
import math
from typing import List

import ollama
import chromadb
from pydantic import BaseModel, ValidationError

import ragFull as base

K = 3
EXTRACT_FILE = "extracted.json"


# ---------------------------------------------------------------
# Step 1: structured extraction with a Pydantic schema
# ---------------------------------------------------------------
class PaperInfo(BaseModel):
    title: str
    authors: List[str]
    organizations: List[str]
    paper_date: str
    main_topic: str
    key_findings: List[str]


def json_from_text(text):
    if "</think>" in text:
        text = text.split("</think>")[-1]
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return text
    return text[start:end + 1]


def extract_paper(text):
    base_prompt = (
        "Extract information from the start of this research paper. Use only "
        "what is written in the text. paper_date is the date shown on the "
        "first page. main_topic is one short phrase. key_findings is up to 3 "
        "short findings taken from the abstract.\n\nTEXT:\n" + text[:6000]
    )
    prompt = base_prompt
    for attempt in range(3):
        response = ollama.chat(
            model=base.CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format=PaperInfo.model_json_schema(),
            options={"temperature": 0, "num_ctx": 8192},
        )
        raw = json_from_text(response["message"]["content"])
        try:
            return PaperInfo.model_validate_json(raw)
        except ValidationError as e:
            print("  attempt", attempt + 1, "failed validation, retrying")
            prompt = (
                base_prompt + "\n\nYour previous answer was invalid: "
                + str(e)[:300] + "\nReturn valid JSON only."
            )
    return None


def extract_all(docs_pages):
    if os.path.exists(EXTRACT_FILE):
        f = open(EXTRACT_FILE, "r")
        saved = json.load(f)
        f.close()
        print("Loaded", EXTRACT_FILE)
        return saved

    results = {}
    for filename in docs_pages:
        pages = docs_pages[filename]
        text = pages[0]
        if len(pages) > 1:
            text = text + "\n" + pages[1]
        print("Extracting", filename)
        info = extract_paper(text)
        if info is None:
            print("  FAILED after 3 attempts")
            results[filename] = {
                "title": filename, "authors": [], "organizations": [],
                "paper_date": "", "main_topic": "", "key_findings": [],
            }
        else:
            results[filename] = info.model_dump()

    f = open(EXTRACT_FILE, "w")
    json.dump(results, f, indent=2)
    f.close()
    return results


# ---------------------------------------------------------------
# Step 2: clean text, chunk on sentences, attach metadata
# ---------------------------------------------------------------
def clean_text(text):
    text = text.replace("-\n", "")   # re-join words hyphenated across lines
    kept = []
    for line in text.split("\n"):
        s = line.strip()
        if s == "":
            continue
        if s.isdigit():              # bare page numbers
            continue
        if s.startswith("arXiv:"):   # arXiv stamp
            continue
        kept.append(s)
    joined = " ".join(kept)
    return re.sub(r"\s+", " ", joined)


def chunk_sentences(text, max_chars, overlap_sentences):
    raw = re.split(r"(?<=[.!?])\s+", text)

    # break up very long "sentences" (equations, tables) so no chunk explodes
    sentences = []
    for s in raw:
        while len(s) > max_chars * 1.5:
            sentences.append(s[:max_chars])
            s = s[max_chars:]
        if s != "":
            sentences.append(s)

    chunks = []
    current = []
    length = 0
    for s in sentences:
        if length + len(s) > max_chars and len(current) > 0:
            chunks.append(" ".join(current))
            # carry over the last sentence(s) as overlap, unless they are huge
            tail = []
            if overlap_sentences > 0:
                tail = current[-overlap_sentences:]
            current = []
            for x in tail:
                if len(x) < max_chars // 2:
                    current.append(x)
            length = 0
            for x in current:
                length += len(x) + 1
        current.append(s)
        length += len(s) + 1
    if len(current) > 0:
        chunks.append(" ".join(current))
    return chunks


def build_clean_chunks(docs_pages, extracted):
    all_chunks = []
    for filename in docs_pages:
        title = extracted[filename]["title"]
        pages = docs_pages[filename]
        for i in range(len(pages)):
            cleaned = clean_text(pages[i])
            pieces = chunk_sentences(cleaned, 800, 1)
            for p in pieces:
                all_chunks.append({
                    "text": p, "source": filename, "page": i + 1, "title": title,
                })
    return all_chunks


# ---------------------------------------------------------------
# Step 3: Chroma collection with metadata + filtering
# ---------------------------------------------------------------
def build_clean_collection(chunks, embeddings):
    client = chromadb.PersistentClient(path="chroma_db")
    try:
        client.delete_collection("docs_clean")
    except Exception:
        pass
    collection = client.create_collection(
        name="docs_clean", metadata={"hnsw:space": "cosine"}
    )
    batch_size = 500
    start = 0
    while start < len(chunks):
        end = min(start + batch_size, len(chunks))
        ids = []
        docs = []
        metas = []
        embs = []
        for i in range(start, end):
            ids.append(str(i))
            docs.append(chunks[i]["text"])
            metas.append({
                "source": chunks[i]["source"],
                "page": chunks[i]["page"],
                "title": chunks[i]["title"],
            })
            embs.append(embeddings[i])
        collection.add(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
        start = end
    return collection


def vector_ids(collection, question, n, source=None):
    q = base.embed_text(question)
    if source is None:
        res = collection.query(query_embeddings=[q], n_results=n)
    else:
        res = collection.query(
            query_embeddings=[q], n_results=n, where={"source": source}
        )
    ids = []
    for s in res["ids"][0]:
        ids.append(int(s))
    return ids


# ---------------------------------------------------------------
# Step 4: keyword search + hybrid (reciprocal rank fusion)
# ---------------------------------------------------------------
STOPWORDS = set([
    "the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "is", "are",
    "was", "were", "what", "which", "how", "does", "do", "did", "by", "with",
    "that", "this", "it", "as", "at", "from", "be", "than", "their", "its",
])


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def build_keyword_index(chunks):
    token_sets = []
    doc_freq = {}
    for c in chunks:
        tokens = set(tokenize(c["text"]))
        token_sets.append(tokens)
        for t in tokens:
            if t not in doc_freq:
                doc_freq[t] = 0
            doc_freq[t] += 1
    idf = {}
    for t in doc_freq:
        idf[t] = math.log(len(chunks) / (1 + doc_freq[t]))
    return token_sets, idf


def keyword_ids(question, token_sets, idf, n):
    terms = []
    for t in tokenize(question):
        if t not in STOPWORDS and t not in terms:
            terms.append(t)
    scores = []
    for i in range(len(token_sets)):
        s = 0.0
        for t in terms:
            if t in token_sets[i] and t in idf:
                s += max(idf[t], 0.0)
        if s > 0:
            scores.append((s, i))
    scores.sort(reverse=True)
    ids = []
    for j in range(min(n, len(scores))):
        ids.append(scores[j][1])
    return ids


def fuse(list_a, list_b, k):
    scores = {}
    for rank in range(len(list_a)):
        i = list_a[rank]
        scores[i] = scores.get(i, 0.0) + 1.0 / (60 + rank)
    for rank in range(len(list_b)):
        i = list_b[rank]
        scores[i] = scores.get(i, 0.0) + 1.0 / (60 + rank)
    ranked = []
    for i in scores:
        ranked.append((scores[i], i))
    ranked.sort(reverse=True)
    out = []
    for j in range(min(k, len(ranked))):
        out.append(ranked[j][1])
    return out


# ---------------------------------------------------------------
# Step 5: let the LLM pick the paper, then filter on it
# ---------------------------------------------------------------
def pick_source(question, extracted):
    listing = ""
    for filename in extracted:
        listing += "- " + filename + ": " + extracted[filename]["title"] + "\n"
    prompt = (
        "Papers:\n" + listing + "\nQuestion: " + question + "\n\n"
        "Which paper is this question most likely about? Answer with only "
        "the filename."
    )
    response = ollama.chat(
        model=base.CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0, "num_ctx": 4096},
    )
    text = response["message"]["content"]
    if "</think>" in text:
        text = text.split("</think>")[-1]
    for filename in extracted:
        if filename in text:
            return filename
    return None


# ---------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------
def to_results(chunks, ids):
    out = []
    for i in ids:
        out.append(chunks[i])
    return out


def hit_rate(search_fn, tests):
    hits = 0
    for t in tests:
        results = search_fn(t[0])
        for r in results:
            if r["source"] == t[1] and r["page"] == t[2]:
                hits += 1
                break
    return hits / len(tests)


def main():
    docs_pages = base.load_all_pdfs("docs")

    print("=== Step 1: structured extraction ===")
    extracted = extract_all(docs_pages)
    for filename in extracted:
        info = extracted[filename]
        print("\n" + filename)
        print("  title:", info["title"])
        print("  date: ", info["paper_date"])
        print("  topic:", info["main_topic"])
        print("  authors:", len(info["authors"]), "| findings:", len(info["key_findings"]))

    print("\n=== Steps 2-3: clean, chunk, embed ===")
    chunks = build_clean_chunks(docs_pages, extracted)
    print("clean chunks:", len(chunks))

    # embed the title together with the text so each chunk knows its paper
    embed_inputs = []
    for c in chunks:
        embed_inputs.append({"text": "Paper: " + c["title"] + "\n" + c["text"]})
    embeddings = base.get_embeddings(embed_inputs, "clean")
    collection = build_clean_collection(chunks, embeddings)
    token_sets, idf = build_keyword_index(chunks)

    # --- A: Project 1 baseline ---
    raw_chunks = base.build_chunks(docs_pages, 800, 100)
    raw_embeddings = base.get_embeddings(raw_chunks, 800)
    raw_collection = base.build_chroma(raw_chunks, raw_embeddings)

    def search_a(question):
        return base.search_chroma(raw_collection, question, K)

    def search_b(question):
        ids = vector_ids(collection, question, K)
        return to_results(chunks, ids)

    def search_c(question):
        v = vector_ids(collection, question, 20)
        w = keyword_ids(question, token_sets, idf, 20)
        return to_results(chunks, fuse(v, w, K))

    print("\n=== Retrieval comparison (top-" + str(K) + " hit rate) ===")
    a = hit_rate(search_a, base.TESTS)
    print("A raw text, fixed chunks (baseline):   ", round(a * 100, 1), "%")
    b = hit_rate(search_b, base.TESTS)
    print("B clean + sentence chunks + title:     ", round(b * 100, 1), "%")
    c = hit_rate(search_c, base.TESTS)
    print("C B + hybrid keyword/vector search:    ", round(c * 100, 1), "%")

    # D: metadata filter chosen by the LLM
    hits = 0
    router_right = 0
    for t in base.TESTS:
        picked = pick_source(t[0], extracted)
        if picked == t[1]:
            router_right += 1
        ids = vector_ids(collection, t[0], K, source=picked)
        found = False
        for r in to_results(chunks, ids):
            if r["source"] == t[1] and r["page"] == t[2]:
                found = True
        if found:
            hits += 1
    n = len(base.TESTS)
    print("D B + LLM-chosen paper filter:         ", round(hits / n * 100, 1), "%")
    print("   router picked the right paper:", router_right, "of", n)


if __name__ == "__main__":
    main()