import json
import time
from typing import TypedDict

import chromadb
import ollama
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from hybrid import hybrid_search, tokenize

from ragp1 import search_chroma, CHAT_MODEL, TESTS

K = 3             # chunks retrieved per search
MAX_RETRIES = 2   # how many times the agent may rewrite the search query
OVERLAP_NEEDED = 0.7   # share of a quote's 3-word groups that must appear in a chunk to count as real

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("docs_800")


# State: the shared notebook that every node reads from and writes to
class State(TypedDict):
    question: str        # what the user asked
    query: str           # the search text currently in use
    docs: list[dict]     # chunks from the latest search
    first_docs: list[dict]  # chunks from the very first search (plain RAG)
    relevant: bool       # did the grader find a real quote
    judge_yes: bool      # did the judge say the quote answers every part (recorded, not used for routing)
    attempts: int        # how many rewrites so far
    tried: list[str]     # every search text used so far
    history: list[dict]  # earlier turns: {"q": ..., "a": ...}
    answer: str
    cite: str            # source and page of the chunk the quote came from


# ask_llm: sends one prompt to the chat model and returns clean text
def ask_llm(prompt):
    response = ollama.chat(
        model = CHAT_MODEL,
        messages = [{"role": "user", "content": prompt}],
        options = {"num_ctx": 8192, "temperature": 0}
    )
    text = response["message"]["content"]
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


# is_yes: True if the model's reply starts with "yes"
def is_yes(text):
    cleaned = text.strip().lower().lstrip("*\"' ")
    return cleaned.startswith("yes")


# format_context: turns chunks into labeled text for a prompt
def format_context(docs):
    context = ""
    for d in docs:
        context += "[" + d["source"] + ", page " + str(d["page"]) + "]\n"
        context += d["text"] + "\n\n"
    return context


# page_hit: True if any chunk comes from the expected file and page
def page_hit(docs, source, page):
    for d in docs:
        if d["source"] == source and d["page"] == page:
            return True
    return False


# contextualize: resets the per-question fields and turns a follow-up into a standalone question
def contextualize(state):
    history = state.get("history", [])
    fresh = {"docs": [], "first_docs": [], "relevant": False, "judge_yes": False,
             "attempts": 0, "tried": [], "answer": "", "cite": ""}

    if len(history) == 0:
        fresh["query"] = state["question"]
        return fresh

    convo = ""
    for turn in history[-2:]:
        convo += "Q: " + turn["q"] + "\nA: " + turn["a"] + "\n"
    prompt = (
        "Conversation so far:\n" + convo + "\n"
        "New question: " + state["question"] + "\n\n"
        "Rewrite the new question so it makes sense on its own. Keep the "
        "user's own wording and do not swap in details from the earlier "
        "answers. If they refer to something by position, such as 'the first "
        "study', rewrite it as its number ('Study 1'). Keep the topic words "
        "from the conversation (the system, method, or deployment being "
        "discussed) so a search finds the right passage. Output only the "
        "rewritten question."
    )
    fresh["query"] = ask_llm(prompt)
    return fresh


# retrieve: searches Chroma with the current query and saves the chunks
def retrieve(state):
    docs = hybrid_search(collection, state["query"], K)
    update = {"docs": docs, "tried": state["tried"] + [state["query"]]}
    if state["attempts"] == 0:
        update["first_docs"] = docs
    return update


# normalize: keeps only lowercase letters and digits so quote matching ignores spacing and punctuation
def normalize(text):
    out = ""
    for ch in text.lower():
        if ch.isalnum():
            out += ch
    return out


# quote_overlap: share of the quote's 3-word groups that also appear in the chunk (1.0 = identical)
def quote_overlap(quote, chunk_text):
    # short fragments (1-2 characters) are ignored, because garbled math symbols break exact matching
    words = []
    for w in tokenize(quote):
        if len(w) >= 3:
            words.append(w)
    if len(words) < 5:
        return 0

    chunk_words = []
    for w in tokenize(chunk_text):
        if len(w) >= 3:
            chunk_words.append(w)
    chunk_groups = {}
    for i in range(len(chunk_words) - 2):
        chunk_groups[chunk_words[i] + " " + chunk_words[i + 1] + " " + chunk_words[i + 2]] = True

    found = 0
    total = 0
    for i in range(len(words) - 2):
        total += 1
        if words[i] + " " + words[i + 1] + " " + words[i + 2] in chunk_groups:
            found += 1
    return found / total


# find_quote_doc: returns the chunk a quoted sentence came from (exact match first, then close match), or None
def find_quote_doc(reply, docs):
    reply = reply.strip().strip("\"'*` ")
    if reply.upper().startswith("NONE"):
        return None

    # try the whole reply, each line, and each sentence (the model may quote one or two sentences, or add a lead-in)
    candidates = [reply]
    for line in reply.split("\n"):
        candidates.append(line)
        for piece in line.split(". "):
            candidates.append(piece)

    for text in candidates:
        q = normalize(text)
        if len(q) < 25:
            continue
        for d in docs:
            if q in normalize(d["text"]):
                return d

    for text in candidates:
        for d in docs:
            if quote_overlap(text, d["text"]) >= OVERLAP_NEEDED:
                return d
    return None


# quote_is_real: True if the quoted sentence really comes from one of the retrieved chunks
def quote_is_real(quote, docs):
    return find_quote_doc(quote, docs) is not None


# grade: asks the model to quote the sentence that answers the question, then checks the quote is real
def grade(state):
    print("GRADING:", state["query"])
    for d in state["docs"]:
        print("   ", d["source"], d["page"], "|", d["text"][:80].replace("\n", " "))
    prompt = (
        "Question: " + state["query"] + "\n\n"
        "Excerpts:\n" + format_context(state["docs"]) +
        "Copy, word for word, the one or two sentences from the excerpts that "
        "directly answer the question (at most two).\n"
        "If no sentence in the excerpts answers it, write NONE.\n"
        "Output only those sentences, or NONE."
    )
    quote = ask_llm(prompt)
    doc = find_quote_doc(quote, state["docs"])
    real = doc is not None
    print("   quote:", quote[:100].replace("\n", " "))
    print("   real quote:", real)

    # the judge's verdict is only recorded: a real quote goes to the answer step either way,
    # because the judge rejected quotes that did answer the question
    answers = False
    if real:
        check = (
            "Question: " + state["question"] + "\n\n"
            "Sentence from a paper: " + quote + "\n\n"
            "Does this sentence state the answer to EVERY part of the question "
            "(every number, name, or condition it asks for)? Answer only YES or NO."
        )
        verdict = ask_llm(check)
        answers = is_yes(verdict)
        print("   answers every part:", answers)

    cite = ""
    if real:
        cite = doc["source"] + " p." + str(doc["page"])
    return {"relevant": real, "judge_yes": answers, "cite": cite}


# rewrite: asks the model for a better search query and counts the attempt
def rewrite(state):
    tried = ""
    for q in state["tried"]:
        tried += "- " + q + "\n"
    prompt = (
        "These search queries did not find useful passages in a set of "
        "research papers:\n" + tried + "\n"
        "Original question: " + state["question"] + "\n\n"
        "Write one better search query. Use specific technical keywords that "
        "would appear in a research paper. Output only the query."
    )
    new_query = ask_llm(prompt)
    return {"query": new_query, "attempts": state["attempts"] + 1}


# generate: answers the question using only the retrieved chunks
def generate(state):
    prompt = (
        "Answer the question using ONLY the context below. Be brief. If the "
        "answer is not in the context, say \"I don't know.\"\n\n"
        "Context:\n" + format_context(state["docs"]) +
        "Question: " + state["question"] + "\nAnswer:"
    )
    answer = ask_llm(prompt)
    if not answer.startswith("I don't know") and state.get("cite", "") != "":
        answer = answer + "\nSource: " + state["cite"]
    history = state.get("history", []) + [{"q": state["question"], "a": answer}]
    return {"answer": answer, "history": history}


# fallback: gives an honest "I don't know" when retries run out
def fallback(state):
    answer = "I don't know. I could not find this in the documents."
    history = state.get("history", []) + [{"q": state["question"], "a": answer}]
    return {"answer": answer, "history": history}


# after_grade: picks the next step (answer, try a new query, or give up)
def after_grade(state):
    if state["relevant"]:
        return "generate"
    if state["attempts"] < MAX_RETRIES:
        return "rewrite"
    return "fallback"


# build_graph: wires the nodes together and adds memory so follow-ups work
def build_graph():
    builder = StateGraph(State)
    builder.add_node("contextualize", contextualize)
    builder.add_node("retrieve", retrieve)
    builder.add_node("grade", grade)
    builder.add_node("rewrite", rewrite)
    builder.add_node("generate", generate)
    builder.add_node("fallback", fallback)

    builder.add_edge(START, "contextualize")
    builder.add_edge("contextualize", "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade", after_grade,
        {"generate": "generate", "rewrite": "rewrite", "fallback": "fallback"}
    )
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("generate", END)
    builder.add_edge("fallback", END)

    # MemorySaver keeps state per thread_id, so a follow-up in the same thread remembers earlier turns
    return builder.compile(checkpointer = MemorySaver())


# run_agent: asks the graph one question inside a conversation thread
def run_agent(graph, question, thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke({"question": question}, config = config)


# evaluate_agent: compares plain RAG (first search) with the agent (after grade/rewrite) on the tests
def evaluate_agent(graph, tests):
    plain_hits = 0
    agent_hits = 0
    total_rewrites = 0
    idk_count = 0
    saved = []
    start = time.time()

    for i in range(len(tests)):
        question = tests[i][0]
        source = tests[i][1]
        page = tests[i][2]

        result = run_agent(graph, question, "eval-" + str(i))

        plain = page_hit(result["first_docs"], source, page)
        agent = page_hit(result["docs"], source, page)
        if plain:
            plain_hits += 1
        if agent:
            agent_hits += 1
        total_rewrites += result["attempts"]
        if result["answer"].startswith("I don't know"):
            idk_count += 1

        print("Q" + str(i + 1), "| plain:", plain, "| agent:", agent,
              "| rewrites:", result["attempts"])
        print("   QUESTION:", question)
        print("   ANSWER:  ", result["answer"].replace("\n", " "))
        saved.append({"n": i + 1, "question": question, "answer": result["answer"],
                      "searched": result["tried"], "page_hit": agent,
                      "real_quote": result["relevant"], "judge_yes": result["judge_yes"]})

    # save every answer so they can be checked by hand against the PDFs
    f = open("agent_answers.json", "w")
    json.dump(saved, f, indent = 2)
    f.close()

    n = len(tests)
    print("\n=== Plain RAG vs agent (top-" + str(K) + " page hit rate) ===")
    print("plain RAG (first search only):", round(plain_hits / n * 100, 1), "%")
    print("agent (after grade/rewrite):  ", round(agent_hits / n * 100, 1), "%")
    print("average rewrites per question:", round(total_rewrites / n, 2))
    print("answered 'I don't know':      ", idk_count, "of", n)
    print("time:", round(time.time() - start, 1), "s")


# main: runs a two-turn memory demo, then the full evaluation
def main():
    graph = build_graph()

    print("=== Multi-turn demo ===")
    r1 = run_agent(graph, "How many products did the Study 2 deployment cover?", "demo")
    print("Q1 answer:", r1["answer"])
    r2 = run_agent(graph, "And how long did the first study run?", "demo")
    print("Q2 searched for:", r2["tried"])
    print("Q2 answer:", r2["answer"])

    print("\n=== Evaluation ===")
    evaluate_agent(graph, TESTS)


if __name__ == "__main__":
    main()