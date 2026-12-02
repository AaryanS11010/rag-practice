import pymupdf
import os
import ollama
import math
import json
import chromadb

CHAT_MODEL = "qwen3:4b"


# load_pdf: returns a list with the text of each page
def load_pdf(path):
    doc = pymupdf.open(path)
    pages = []
    for page in doc:
        pages.append(page.get_text())

    doc.close()
    return pages


# chunk_text: splits text into overlapping pieces of chunk_size characters
def chunk_text(text, chunk_size, overlap):
    start = 0
    step = chunk_size - overlap
    strings = []

    while start < len(text):
        chunk = text[start: start + chunk_size]
        strings.append(chunk)
        start += step
    return strings


# embed_text: turns text into a 768-number vector
def embed_text(text):
    result = ollama.embed(model="nomic-embed-text", input=text)
    return result["embeddings"][0]


# cosine_similarity: scores how close two vectors are (higher = more similar)
def cosine_similarity(a, b):
    dot = 0
    sum_a = 0
    sum_b = 0

    for i in range(len(a)):
        dot += a[i] * b[i]
        sum_a += a[i] * a[i]
        sum_b += b[i] * b[i]

    length_a = math.sqrt(sum_a)
    length_b = math.sqrt(sum_b)
    return dot / (length_a * length_b)


# search: hand-built search, scores every chunk and returns the top k
def search(chunks, embs, question, k):
    scores = []
    q = embed_text(question)
    for i in range(len(chunks)):
        score = cosine_similarity(q, embs[i])
        scores.append((score, i))

    scores.sort(reverse = True)
    results = []

    for j in range(k):
        chunknum = scores[j][1]
        results.append(chunks[chunknum])

    return results


# search_chroma: same job as search, but asks Chroma for the top k chunks
def search_chroma(collection, question, k):
    q = embed_text(question)
    res = collection.query(query_embeddings = [q], n_results = k)

    results = []
    for j in range(len(res["documents"][0])):
        results.append({"text": res["documents"][0][j],
                        "source": res["metadatas"][0][j]["source"],
                        "page": res["metadatas"][0][j]["page"]})
    return results


# ask: finds the top k chunks, gives them to the chat model, returns answer + sources
def ask(collection, question, k):
    results = search_chroma(collection, question, k)

    context = ""
    for r in results:
        context += "[" + r["source"] + ", page " + str(r["page"]) + "]\n"
        context += r["text"] + "\n\n"

    prompt = (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say \"I don't know.\"\n\n"
        "Context:\n" + context +  "Question: " + question + "\nAnswer:"
    )
    response = ollama.chat(
        model = CHAT_MODEL,
        messages = [{"role": "user", "content": prompt}],
        options ={"num_ctx": 8192}
    )
    answer = response["message"]["content"]

    sources = []
    for r in results:
        label = r["source"] + " p." + str(r["page"])
        if label not in sources:
            sources.append(label)
    return answer, sources


# TESTS: 20 questions, each with the file and page where the answer is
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


# evaluate: counts how many questions get the right file and page in the top k
def evaluate(collection, tests, k):
    hits = 0
    for t in tests:
        question = t[0]
        source = t[1]
        page = t[2]

        results = search_chroma(collection, question, k)

        found = False
        for r in results:
            if r["source"] == source and r["page"] == page:
                found = True

        if found:
            hits +=1
        else:
            print("MISS: ", question)

    percent = round(hits / len(tests) * 100, 1)
    print("hits out of total: ", hits)
    return percent

# build_chunks: splits every PDF into chunks of the given size, tagged with source and page
def build_chunks(size, overlap):
    chunks_out = []
    filenames = sorted(os.listdir("docs"))
    for filename in filenames:
        if not filename.endswith(".pdf"):
            continue

        path = "docs/" + filename
        pages = load_pdf(path)

        for i in range(len(pages)):
            chunks = chunk_text(pages[i], size, overlap)
            for c in chunks:
                chunks_out.append({"text": c, "source": filename, "page": i + 1})
    
    return chunks_out


# get_embeddings: gets one vector per chunk, cached in embeddings_<size>.json
def get_embeddings(chunks, size):
    cache_file = "embeddings_" + str(size) + ".json"
    embeddings_out = []
    
    if os.path.exists(cache_file):
        f = open(cache_file, "r")
        embeddings_out = json.load(f)
        f.close()
    
    if len(chunks) != len(embeddings_out):
        embeddings_out = []
        for i in range(len(chunks)):
            embed = embed_text(chunks[i]["text"])
            embeddings_out.append(embed)
        
            if (i + 1) % 100 == 0:
                print("working...")
        
        f = open(cache_file, "w")
        json.dump(embeddings_out, f)
        f.close()
        
    return embeddings_out


# build_collection: stores chunks and vectors in a Chroma collection named docs_<size>
def build_collection(chunks, embs, size):
    client = chromadb.PersistentClient(path = "chroma_db")
    collection = client.get_or_create_collection(name = "docs_" + str(size), metadata={"hnsw:space" : "cosine"})

    if collection.count() == 0:
        ids = []
        documents = []
        metadatas = []
        chroma_embeddings = []

        for i in range(len(chunks)):
            ids.append(str(i))
            documents.append(chunks[i]["text"])
            metadatas.append({"source": chunks[i]["source"], "page": chunks[i]["page"]})
            chroma_embeddings.append(embs[i])

        collection.add(ids =ids, documents = documents, metadatas = metadatas, embeddings = chroma_embeddings)
    
    return collection


# compare chunk sizes: build, embed, store, and score each one
if __name__ == "__main__":
    for size in [400, 800, 1500]:
        chunks = build_chunks(size, 100)
        embs = get_embeddings(chunks, size)
        collection = build_collection(chunks, embs, size)
        score = evaluate(collection, TESTS, 3)
        print("chunk size", size, ":", len(chunks), "chunks,", score, "%")