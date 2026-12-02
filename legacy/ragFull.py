# LEGACY: earlier draft of Project 1. ragp1.py is the version behind the README results.
# Warning: writes embeddings_<size>.json, the same cache files ragp1.py uses.

import os
import json
import math
import time

import pymupdf
import ollama
import chromadb

CHAT_MODEL = "qwen3:4b"
EMBED_MODEL = "nomic-embed-text"


# ---------------------------------------------------------------
# STEP 1: load PDFs (one string per page)
# ---------------------------------------------------------------
def load_pdf(path):
    doc = pymupdf.open(path)
    pages = []
    for page in doc:
        pages.append(page.get_text())
    doc.close()
    return pages


def load_all_pdfs(folder):
    docs_pages = {}
    for filename in os.listdir(folder):
        if not filename.endswith(".pdf"):
            continue
        docs_pages[filename] = load_pdf(folder + "/" + filename)
    return docs_pages


# ---------------------------------------------------------------
# STEP 2: chunking
# ---------------------------------------------------------------
def chunk_text(text, chunk_size, overlap):
    start = 0
    step = chunk_size - overlap
    chunks = []
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += step
    return chunks


# ---------------------------------------------------------------
# STEP 3: build all_chunks with source + page
# ---------------------------------------------------------------
def build_chunks(docs_pages, chunk_size, overlap):
    all_chunks = []
    for filename in docs_pages:
        pages = docs_pages[filename]
        for i in range(len(pages)):
            pieces = chunk_text(pages[i], chunk_size, overlap)
            for c in pieces:
                all_chunks.append({"text": c, "source": filename, "page": i + 1})
    return all_chunks


# ---------------------------------------------------------------
# STEP 4: embeddings
# ---------------------------------------------------------------
def embed_text(text):
    result = ollama.embed(model=EMBED_MODEL, input=text)
    return result["embeddings"][0]


# ---------------------------------------------------------------
# STEP 5: cosine similarity
# ---------------------------------------------------------------
def cosine_similarity(a, b):
    dot = 0
    sum_a = 0
    sum_b = 0
    for i in range(len(a)):
        dot += a[i] * b[i]
        sum_a += a[i] * a[i]
        sum_b += b[i] * b[i]
    return dot / (math.sqrt(sum_a) * math.sqrt(sum_b))


# ---------------------------------------------------------------
# STEP 6: embed every chunk once, save to disk
# ---------------------------------------------------------------
def get_embeddings(chunks, chunk_size):
    cache_file = "embeddings_" + str(chunk_size) + ".json"

    if os.path.exists(cache_file):
        f = open(cache_file, "r")
        saved = json.load(f)
        f.close()
        if len(saved) == len(chunks):
            print("Loaded cached embeddings for size", chunk_size)
            return saved

    print("Embedding", len(chunks), "chunks (size " + str(chunk_size) + ")...")
    embeddings = []
    for i in range(len(chunks)):
        embeddings.append(embed_text(chunks[i]["text"]))
        if (i + 1) % 100 == 0:
            print("  embedded", i + 1, "of", len(chunks))

    f = open(cache_file, "w")
    json.dump(embeddings, f)
    f.close()
    return embeddings


# ---------------------------------------------------------------
# STEP 7: hand-built vector search
# ---------------------------------------------------------------
def search_manual(question, chunks, embeddings, k):
    q = embed_text(question)
    scores = []
    for i in range(len(chunks)):
        s = cosine_similarity(q, embeddings[i])
        scores.append((s, i))
    scores.sort(reverse=True)

    results = []
    for j in range(k):
        results.append(chunks[scores[j][1]])
    return results


# ---------------------------------------------------------------
# STEP 8: Chroma
# ---------------------------------------------------------------
def build_chroma(chunks, embeddings):
    client = chromadb.PersistentClient(path="chroma_db")
    try:
        client.delete_collection("docs")
    except Exception:
        pass
    collection = client.create_collection(name="docs", metadata={"hnsw:space": "cosine"})

    batch_size = 500
    start = 0
    while start < len(chunks):
        ids = []
        docs = []
        metas = []
        embs = []
        end = min(start + batch_size, len(chunks))
        for i in range(start, end):
            ids.append(str(i))
            docs.append(chunks[i]["text"])
            metas.append({"source": chunks[i]["source"], "page": chunks[i]["page"]})
            embs.append(embeddings[i])
        collection.add(ids=ids, documents=docs, metadatas=metas, embeddings=embs)
        start = end
    return collection


def search_chroma(collection, question, k):
    q = embed_text(question)
    res = collection.query(query_embeddings=[q], n_results=k)
    results = []
    for i in range(len(res["documents"][0])):
        results.append({
            "text": res["documents"][0][i],
            "source": res["metadatas"][0][i]["source"],
            "page": res["metadatas"][0][i]["page"],
        })
    return results


# ---------------------------------------------------------------
# STEP 9: answer with the LLM using only retrieved context
# ---------------------------------------------------------------
def ask(question, search_fn, k=4):
    top = search_fn(question, k)

    context = ""
    for c in top:
        context += "[" + c["source"] + ", page " + str(c["page"]) + "]\n"
        context += c["text"] + "\n\n"

    prompt = (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say \"I don't know.\"\n\n"
        "Context:\n" + context +
        "Question: " + question + "\nAnswer:"
    )

    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"num_ctx": 8192},
    )
    answer = response["message"]["content"]

    sources = []
    for c in top:
        label = c["source"] + " p." + str(c["page"])
        if label not in sources:
            sources.append(label)
    return answer, sources


# ---------------------------------------------------------------
# STEP 10: evaluation
# ---------------------------------------------------------------
# FILL THIS IN with 15-20 real questions. For each one, open the PDF,
# find the page that answers it, and write (question, filename, page).
# Page numbers start at 1. These three are only examples of the format.
TESTS = [
    ("How many products did the three-month Study 2 inventory-ordering deployment cover?", "ragTest3.pdf", 4),
    ("What aggregate-inbound MAPE did the simulator reach in Study 1 and Study 2 when it replayed realized exogenous sequences against realized outcomes?", "ragTest3.pdf", 4),
    ("In Study 2, which forecast horizon had the largest MAPE reduction from online calibration, and what were the before and after values?", "ragTest3.pdf", 5),
    ("What lookback length H and forecast horizon L does the response forecaster use, and what is the encoder output dimension?", "ragTest3.pdf", 9),
    ("How many multi-slide patients were used to measure NEO's intraclass correlation, and what ICC(1,1) did it reach?", "ragTest2.pdf", 10),
    ("How much did NEO's predictions change, in median relative terms, when only 50 patches were used instead of all patches?", "ragTest2.pdf", 10),
    ("Which ten genes were most associated with pCR on the cross-validation cohorts?", "ragTest2.pdf", 10),
    ("Which algorithm and which data subset were used to fit the ICA model that reduces H&E-inferred expression to five components?", "ragTest2.pdf", 15),
    ("How many folds does model development use under the multiple-source cross-validation protocol, and what does each fold hold out?", "ragTest2.pdf", 15),
    ("According to the proposition on regularization of posterior curvature, what is the condition number of the diffusion curvature at t = 0 and at t = 1?", "ragTest4.pdf", 9),
    ("In the linear-Gaussian ellipse tests, what dimension and what epsilon are used to construct the prior covariance Sigma = Q Lambda Q^T + epsilon I?", "ragTest4.pdf", 14),
    ("In Case 3 with sparse observation, what KL divergence did the perturbed state-space 3DEnVar still have after 50,000 iterations?", "ragTest4.pdf", 18),
    ("In the heterogeneous Lorenz-96 experiment, what localization radius was chosen and what fraction of the state is observed?", "ragTest4.pdf", 21),
    ("Between what KL values does EnSF plateau in the ill-conditioned Gaussian cases, and why is the flow-based update not exact?", "ragTest4.pdf", 24),
    ("Who initiated the systematic study of quantum dynamical optimization algorithms under the name Quantum Hamiltonian Descent?", "ragTest.pdf", 3),
    ("For central-path Schrodinger operators built from the Laplace-Beltrami operator of a barrier metric, what do the spectral-gap bounds avoid compared with Euclidean methods?", "ragTest.pdf", 5),
    ("What is oversampling in the global spectral method, and which function space must the quadrature rule integrate exactly?", "ragTest.pdf", 8),
    ("How many qubits does the global spectral method need on the flat torus, and how large is Q?", "ragTest.pdf", 12),
    ("What condition on N and q gives the Galerkin error bound for the Dyson series approach, and what is the bound?", "ragTest.pdf", 20),
    ("Which proposition bounds the potential error from interpolation, and which Sobolev space must the periodic extension belong to?", "ragTest.pdf", 100),
]


def evaluate(search_fn, tests, k=3):
    hits = 0
    for t in tests:
        question = t[0]
        source = t[1]
        page = t[2]
        results = search_fn(question, k)
        found = False
        for r in results:
            if r["source"] == source and r["page"] == page:
                found = True
        if found:
            hits += 1
    return hits / len(tests)


# ---------------------------------------------------------------
# RUN EVERYTHING
# ---------------------------------------------------------------
if __name__ == "__main__":
    docs_pages = load_all_pdfs("docs")

    # --- chunk size comparison (hand-built search) ---
    print("\n=== Chunk size comparison (top-3 hit rate) ===")
    for size in [400, 800, 1500]:
        overlap = size // 8
        chunks = build_chunks(docs_pages, size, overlap)
        embeddings = get_embeddings(chunks, size)

        def manual_fn(question, k):
            return search_manual(question, chunks, embeddings, k)

        score = evaluate(manual_fn, TESTS, 3)
        print("chunk size", size, "->", len(chunks), "chunks, top-3 hit rate:", round(score * 100, 1), "%")

    # --- hand-built vs Chroma at size 800 ---
    print("\n=== Hand-built vs Chroma (size 800) ===")
    chunks = build_chunks(docs_pages, 800, 100)
    embeddings = get_embeddings(chunks, 800)
    collection = build_chroma(chunks, embeddings)

    def manual_fn(question, k):
        return search_manual(question, chunks, embeddings, k)

    def chroma_fn(question, k):
        return search_chroma(collection, question, k)

    t0 = time.time()
    manual_score = evaluate(manual_fn, TESTS, 3)
    manual_time = time.time() - t0

    t0 = time.time()
    chroma_score = evaluate(chroma_fn, TESTS, 3)
    chroma_time = time.time() - t0

    print("hand-built: hit rate", round(manual_score * 100, 1), "%, time", round(manual_time, 1), "s")
    print("chroma:     hit rate", round(chroma_score * 100, 1), "%, time", round(chroma_time, 1), "s")

    # --- full answer demo ---
    print("\n=== Answer demo ===")
    answer, sources = ask(TESTS[0][0], chroma_fn)
    print(answer)
    print("Sources:", sources)