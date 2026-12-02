# RAG practice: an experiment log

A question-answering pipeline over four arXiv papers, built step by step: chunking and vector search, hybrid search, a LangGraph agent that grades its own retrieval, a model comparison, and structured extraction. Models run locally (Ollama and Hugging Face) with Chroma as the vector store.

## Setup

Tested with Python 3.12 on macOS. Windows steps are [below](#windows). Run every command from the repo root, because the scripts use relative paths.

### macOS (and Linux)

Install [Ollama](https://ollama.com/download) and Python 3.12 first.

```bash
python3.12 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
ollama pull qwen3:4b
```

```bash
ollama pull nomic-embed-text
```

### Windows

These steps have not been tested on a Windows machine. The pinned package versions do publish Windows (x64) or platform-independent builds on PyPI.

First install Ollama and Python 3.12, either with the two commands below or with the installers from [ollama.com](https://ollama.com/download) and [python.org](https://www.python.org/downloads/).

```powershell
winget install Ollama.Ollama
```

```powershell
winget install Python.Python.3.12
```

Then open a new PowerShell window in the repo folder, so it picks up both programs.

```powershell
py -3.12 -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, allow scripts for this window only and activate again. In Command Prompt, use `.venv\Scripts\activate.bat` instead.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

```powershell
pip install -r requirements.txt
```

```powershell
ollama pull qwen3:4b
```

```powershell
ollama pull nomic-embed-text
```

The scripts print math symbols from the papers. To avoid encoding errors, especially when redirecting output to a file, turn on Python's UTF-8 mode in each new window:

```powershell
$env:PYTHONUTF8 = "1"
```

The `python ...` commands in [Run order](#run-order) are the same on Windows. Two differences:

- `compare_models.py` only uses the Apple GPU (MPS) or the CPU. On Windows it runs Llama on the CPU, even with an NVIDIA card, so it is much slower and needs roughly 13 GB of free RAM for the weights. The timings below do not carry over.
- To rebuild from scratch, use:

```powershell
Remove-Item -Recurse -Force chroma_db, embeddings_*.json
```

### Papers

The PDFs are not in this repo. Download them from arXiv and save them in `docs/` under these exact names, because the test questions refer to the filenames.

| arXiv ID | Save as | Title |
|---|---|---|
| [2610.03673](https://arxiv.org/abs/2610.03673) | `docs/ragTest.pdf` | Quantum Simulation on Riemannian Manifolds |
| [2610.03693](https://arxiv.org/abs/2610.03693) | `docs/ragTest2.pdf` | Transcriptome-informed multi-modal AI for predicting neoadjuvant therapy response from breast cancer biopsies |
| [2610.03662](https://arxiv.org/abs/2610.03662) | `docs/ragTest3.pdf` | Forecasting from Counterfactual Simulator Rollouts: A Sim2Real Evaluation |
| [2609.27243](https://arxiv.org/abs/2609.27243) | `docs/ragTest4.pdf` | From Variational Optimization to Flow-Based Transport: Posterior-Geometry Regularization for Ill-Conditioned Data Assimilation |

The runs here used version 1 of each paper. Page numbers in the tests may not match a later version.

### Llama access (only for `compare_models.py`)

`meta-llama/Llama-3.2-3B-Instruct` is a gated model. Request access on its [Hugging Face page](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct), wait for approval, then log in once:

```bash
hf auth login
```

The token stays in your local Hugging Face login. Do not put it in the code. The first run downloads several GB of model weights.

### Run order

| Step | Command | What it does |
|---|---|---|
| 1 | `python ragp1.py` | Chunks and embeds the papers, builds the Chroma collections, compares chunk sizes. Run this first: every later script reads the `docs_800` collection. |
| 2 | `python compare_retrieval.py` | Vector vs hybrid search at top 3 and top 5. |
| 3 | `python agent.py` | Two-turn memory demo, then the 20-question agent run. Overwrites `agent_answers.json`. |
| 4 | `python extract.py` | Extracts structured fields from each paper into `extracted_papers.json`. |
| 5 | `python compare_models.py` | Qwen3-4B vs Llama-3.2-3B on 10 questions. |

To rebuild from scratch after changing the papers or the chunking, delete `chroma_db/` and `embeddings_*.json`, then run step 1 again.

### Files

| File | Role |
|---|---|
| `ragp1.py` | Loading, chunking, embeddings, Chroma, the 20 test questions |
| `hybrid.py` | BM25 plus vector search, merged with reciprocal rank fusion |
| `compare_retrieval.py` | Retrieval comparison |
| `agent.py` | LangGraph agent: retrieve, grade, rewrite, answer or refuse |
| `extract.py` | Pydantic-validated extraction |
| `compare_models.py` | Model comparison |
| `agent_answers.json` | Saved answers and judge verdicts from the latest agent run |
| `extracted_papers.json` | Saved extraction output |
| `legacy/` | Earlier drafts, kept for reference. The results below do not come from them. |

**Why there are two hybrid searches.** `hybrid.py` searches the whole collection and is what the retrieval and agent results use. `extract.py` has a simpler one (word counting instead of BM25) because it searches inside one paper at a time, which `hybrid.py` cannot do yet. Merging them means adding a source filter to `hybrid.py`, then rerunning and rechecking the extraction.

## Results

Setup: 4 papers, 1,031 chunks (800 characters, 100 overlap), `nomic-embed-text` embeddings, Chroma, Qwen3-4B via Ollama. Retrieval is scored on 20 questions with known source pages. A question counts as a hit if a chunk from the right file and page is in the top 3.

### Chunk size (vector search only)

| Chunk size | Chunks | Top-3 page hit |
|---|---|---|
| 400 | 2,245 | 95% |
| 800 | 1,031 | 90% |
| 1500 | 584 | 85% |

All three use 100 characters of overlap. The later experiments use 800.

### Vector vs hybrid search (800-character chunks)

| | Vector | Hybrid (BM25 + vector) |
|---|---|---|
| Top-3 page hit | 90% | 100% |
| Top-3 answer-text hits (5 questions checked by hand) | 2 of 5 | 4 of 5 |
| Top-5 page hit | 100% | 100% |
| Top-5 answer-text hits (same 5 questions) | 4 of 5 | 4 of 5 |

At top 5, vector search catches up on both measures. The hybrid gain is a top-3 gain.

### Agent runs (20 questions, hybrid search)

| Version | Plain RAG | Agent | "I don't know" | Time |
|---|---|---|---|---|
| Quote grader | 100% | 95% | 3 of 20 | ~18 min |
| + fuzzy quote match, two-sentence quotes, citations | 100% | 100% | 0 of 20 | 17.5 min |
| + "quote must answer every part" check | 100% | 100% | 5 of 20 | 27.8 min |
| + judge verdict recorded but no longer blocking (current code) | 100% | 100% | 0 of 20 | 22.0 min |

"Plain RAG" is the page hit of the first search. "Agent" is the page hit of the last search, after any rewrites. Hybrid retrieval moved the numbers. The agent loop did not improve page hit over plain RAG.

### Answer check (hand-checked against the PDFs)

**Strict judge** ("quote must answer every part" blocks the answer):

- 14 of 20 fully correct
- 1 partly correct (the definition of oversampling)
- 2 correct refusals (the answer text was never retrieved)
- 3 refusals of answerable questions: Q5 and Q6 clearly wrong, Q3 borderline
- 0 confident wrong answers

**Judge not blocking** (current code). The six questions where the judge rejected a real quote were checked against the PDFs for this run. The other 14 answers are identical to the previous run.

| | Strict judge | Judge not blocking |
|---|---|---|
| Fully correct | 14 | 17 |
| Partly correct | 1 | 2 |
| Correct refusals | 2 | 0 |
| Refusals of answerable questions | 3 | 0 |
| Confident wrong answers | 0 | 1 |

- Q3, Q5 and Q6 are now answered correctly.
- Q10 is now confidently wrong: it says the condition number is 1 at t = 0 and λmax/λmin at t = 1, which is the wrong way round. The retrieved chunk stops just before the statement that gives the answer.
- Q13 is now partly correct: it gives the radius (4) and says "I don't know" for the observed fraction, which was not retrieved. The "I don't know" count above only counts answers that start with it, so this one is not included.

### Model comparison (same chunks from vector search, first 10 questions)

- Qwen3-4B (Ollama) and Llama-3.2-3B (Hugging Face) gave the same facts on Q1-Q8.
- On the one question whose answer was not retrieved (Q10), Qwen3-4B answered confidently and wrongly, while Llama said "I don't know".
- Average time per question was 20.0 s for Qwen3-4B and 2.6 s for Llama. Qwen3-4B reasons before answering, and the two ran on different setups, so the timing is not a clean comparison.

### Extraction

Titles were correct for all 4 papers. The other fields have not been checked by hand.

## What broke and why

### The stale cache and the silent 0%

A run reported 0% and raised no error. The output and the exact cause were not recorded, so they are not reconstructed here. What the code shows is why this kind of failure can be silent:

- Embeddings are cached in `embeddings_<size>.json`. The filename records the chunk size and nothing about the text.
- `ragp1.py` recomputes only if the number of cached vectors differs from the number of chunks. A change that keeps the count the same (different order, different text) would pair old vectors with new chunks.
- `build_collection` adds data only when the Chroma collection is empty. A non-empty collection is reused even if the chunks have changed.
- A retrieval miss is a normal result, so stale data shows up as a low score and not as an exception.

The scripts in `legacy/` write to the same cache filenames, which makes this easier to hit. `legacy/ragFull.py` reads the PDFs in `os.listdir` order, while `ragp1.py` sorts them. On the machine used here those orders differ, yet both give 1,031 chunks at size 800, so either script would accept the other's `embeddings_800.json` and attach vectors to the wrong chunks. Delete the cache when switching between them. A proper fix, not yet done, is to key the cache and the collection on a hash of the chunk texts and the embedding model name.

**Lesson:** treat a score of exactly 0% as a likely pipeline bug before blaming the retriever.

### The graders: too lenient, then too strict

- **Yes/no grader (vector search): too lenient.** Asking the model whether the chunks were relevant left the agent at 90% page hit, the same as plain RAG. The loop added no value.
- **Quote grader (vector search): too strict.** The model had to copy the answering sentence, and code checked that the copy appeared in a chunk. Page hit fell to 80% with 5 of 20 "I don't know", in about 21 minutes. A rejected grade triggers a query rewrite and the score uses the last search, so a rewrite can lose a page that the first search had found.
- **Loosening the match.** Math garbled by PDF extraction breaks exact matching. Matching on overlapping three-word groups, allowing two sentences and adding citations (on top of hybrid search) took refusals to 0 of 20.
- **Tightening again.** A second check, asking whether the quote answers every part of the question, brought refusals back to 5 of 20. Two are right. In the other three, the judge rejected a real quote.

- **Letting real quotes through.** The judge's verdict is now recorded in `agent_answers.json` but does not block. It rejected a real quote on six questions. On four (Q3, Q5, Q6, Q12) the answer from those chunks was correct. On the other two (Q10, Q13) the rejection was justified, because the chunks did not hold the whole answer. The answer step handled Q13 honestly and got Q10 wrong, although its prompt allows "I don't know".

**Lesson:** a quote that really is in the paper can still fail to answer the question. The strict judge traded three lost answers for no wrong ones; removing its veto traded them back for one wrong answer. Which is better depends on what a wrong answer costs. With the veto gone, the judge call only adds a log entry and some run time.

### The agent did not beat plain RAG

With hybrid search, the first retrieval already hit the right page on all 20 questions, so rewrites had nothing left to gain on this metric. The improvement over the vector-search runs came from retrieval. What the agent added was citations and a refusal path, at the cost of run time. In the current version that path was never taken on the 20 questions.

## Limitations

- **Evaluation.** The same 20 questions were used to find and fix problems, so these numbers are optimistic. There is no held-out set.
- **Page hit is not answer accuracy.** It measures retrieval. The current agent scores 100% page hit, including on Q10, which it answers wrongly: the right page was retrieved, but not the text with the answer.
- **Agent.** The strict-judge version refused 5 of 20: two correctly, Q5 and Q6 wrongly, and Q3 borderline. The current version refuses none and answers Q10 wrongly. The judge change was chosen after seeing those refusals on these same questions.
- **Small sample.** The 95% vs 85% chunk-size gap and the hybrid gain come from one corpus. On 20 questions, one question is 5 points.
- **Extraction is unfinished.** Only the titles are checked. The planned metadata cleaning, the `pymupdf` vs `pdfplumber` comparison, and feeding the metadata back into Chroma are not done. `legacy/extractRagFull.py` has an earlier attempt at cleaning and metadata filtering, with no checked results.
- **Tests.** There are no automated tests.
