import json
import time

import chromadb
import ollama
from pydantic import BaseModel, Field, ValidationError, field_validator

from ragp1 import embed_text, CHAT_MODEL

MAX_TRIES = 3          # how many times to ask the model before giving up on a paper
CONTEXT_CHARS = 6000   # how much paper text goes into one extraction prompt

# one search query per field we want to fill in
FIELD_QUERIES = [
    "title abstract main contribution of this paper",
    "methods approach algorithm model used",
    "datasets experiments benchmark systems tested",
    "results findings accuracy improvement performance",
    "limitations future work weaknesses",
]

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("docs_800")


# PaperInfo: the exact shape the extracted data must have (Pydantic checks it)
class PaperInfo(BaseModel):
    title: str = Field(min_length=3)
    main_topic: str = Field(min_length=3)
    methods: list[str] = Field(min_length=1)
    datasets_or_systems: list[str]
    key_results: list[str] = Field(min_length=1)
    limitations: str

    # not_placeholder: rejects empty-sounding answers like "not stated" for title and topic
    @field_validator("title", "main_topic")
    @classmethod
    def not_placeholder(cls, v):
        if v.strip().lower() in ["not stated", "unknown", "n/a", "none"]:
            raise ValueError("must be a real value, not a placeholder")
        return v


# load_all_chunks: reads every stored chunk (text, source, page) out of Chroma
def load_all_chunks():
    res = collection.get(include=["documents", "metadatas"])
    chunks = []
    for i in range(len(res["documents"])):
        chunks.append({"text": res["documents"][i],
                       "source": res["metadatas"][i]["source"],
                       "page": res["metadatas"][i]["page"]})
    return chunks


# chunk_key: a short id for a chunk so two searches can be merged
def chunk_key(c):
    return c["source"] + "|" + str(c["page"]) + "|" + c["text"][:80]


# vector_search: finds the closest chunks by meaning, only inside one paper
def vector_search(query, k, source):
    q = embed_text(query)
    res = collection.query(query_embeddings = [q], n_results = k,
                           where = {"source": source})
    results = []
    for j in range(len(res["documents"][0])):
        results.append({"text": res["documents"][0][j],
                        "source": res["metadatas"][0][j]["source"],
                        "page": res["metadatas"][0][j]["page"]})
    return results


# keyword_search: finds chunks containing the most query words, only inside one paper
def keyword_search(all_chunks, query, k, source):
    words = query.lower().split()
    scored = []
    for i in range(len(all_chunks)):
        c = all_chunks[i]
        if c["source"] != source:
            continue
        text = c["text"].lower()
        score = 0
        for w in words:
            if w in text:
                score += 1
        if score > 0:
            scored.append((score, i))

    scored.sort(reverse = True)
    results = []
    for j in range(min(k, len(scored))):
        results.append(all_chunks[scored[j][1]])
    return results


# Why not hybrid.py? Extraction searches inside one paper at a time, and hybrid.py
# searches the whole collection with no source filter. This simpler version (word
# counting, not BM25) produced extracted_papers.json; retrieval results use hybrid.py.
# hybrid_search: merges the vector and keyword rankings (reciprocal rank fusion)
def hybrid_search(all_chunks, query, k, source):
    vec = vector_search(query, 10, source)
    key = keyword_search(all_chunks, query, 10, source)

    scores = {}
    by_key = {}
    for rank in range(len(vec)):
        kk = chunk_key(vec[rank])
        by_key[kk] = vec[rank]
        scores[kk] = scores.get(kk, 0) + 1 / (60 + rank)
    for rank in range(len(key)):
        kk = chunk_key(key[rank])
        by_key[kk] = key[rank]
        scores[kk] = scores.get(kk, 0) + 1 / (60 + rank)

    ranked = []
    for kk in scores:
        ranked.append((scores[kk], kk))
    ranked.sort(reverse = True)

    results = []
    for j in range(min(k, len(ranked))):
        results.append(by_key[ranked[j][1]])
    return results


# gather_context: starts with the paper's first page (title, abstract), then adds the best chunks for each field
def gather_context(all_chunks, source):
    seen = []
    context = ""

    first_page = 0
    for c in all_chunks:
        if c["source"] == source and c["page"] == 1 and first_page < 3:
            seen.append(chunk_key(c))
            context += "[page 1]\n" + c["text"] + "\n\n"
            first_page += 1

    for q in FIELD_QUERIES:
        for c in hybrid_search(all_chunks, q, 2, source):
            kk = chunk_key(c)
            if kk in seen:
                continue
            seen.append(kk)
            context += "[page " + str(c["page"]) + "]\n" + c["text"] + "\n\n"
    return context[:CONTEXT_CHARS]


# find_json: cuts out the {...} part of a reply in case the model added extra words
def find_json(text):
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return text
    return text[start: end + 1]


# extract_paper: asks for JSON, validates it, and retries with the error if it is invalid
def extract_paper(context):
    schema = PaperInfo.model_json_schema()
    base_prompt = (
        "Read these excerpts from one research paper and fill in the fields. "
        "The title is near the start of the first excerpt. "
        "Use only facts stated in the excerpts. Keep every value short. "
        "Only the limitations field may say \"not stated\".\n\n"
        "Excerpts:\n" + context
    )
    prompt = base_prompt

    for attempt in range(1, MAX_TRIES + 1):
        response = ollama.chat(
            model = CHAT_MODEL,
            messages = [{"role": "user", "content": prompt}],
            format = schema,
            options = {"num_ctx": 8192, "temperature": 0}
        )
        raw = response["message"]["content"]
        if "</think>" in raw:
            raw = raw.split("</think>")[-1]
        raw = find_json(raw.strip())

        try:
            info = PaperInfo.model_validate_json(raw)
            return info, attempt
        except ValidationError as e:
            prompt = (base_prompt + "\n\nYour last answer was invalid:\n" + str(e) +
                      "\nFix it and answer again.")
    return None, MAX_TRIES


# run_extraction: extracts every paper, saves the results, and prints a summary
def run_extraction():
    all_chunks = load_all_chunks()
    sources = []
    for c in all_chunks:
        if c["source"] not in sources:
            sources.append(c["source"])
    sources.sort()

    results = {}
    first_try = 0
    valid = 0
    total_tries = 0
    start = time.time()

    for source in sources:
        print("Extracting", source, "...")
        context = gather_context(all_chunks, source)
        info, tries = extract_paper(context)
        total_tries += tries

        if info is None:
            print("  FAILED after", tries, "tries")
            results[source] = None
            continue

        valid += 1
        if tries == 1:
            first_try += 1
        results[source] = info.model_dump()
        print("  ok in", tries, "try/tries:", info.title)

    f = open("extracted_papers.json", "w")
    json.dump(results, f, indent = 2)
    f.close()

    n = len(sources)
    print("\n=== Extraction summary ===")
    print("papers:", n)
    print("valid after retries:", valid, "of", n)
    print("valid on first try: ", first_try, "of", n)
    print("average tries:      ", round(total_tries / n, 2))
    print("time:", round(time.time() - start, 1), "s")
    print("Saved to extracted_papers.json. Open it and check the fields against the PDFs.")


if __name__ == "__main__":
    run_extraction()