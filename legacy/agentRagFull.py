# LEGACY: earlier draft of the agent. agent.py is the version behind the README results.
# Run from the repo root as: python legacy/agentRagFull.py

"""
PROJECT 2: Agentic RAG with LangGraph (fully local, Ollama)

Needs: pip install langgraph      (ollama, chromadb, pymupdf already installed)
Keep ragFull.py (your Project 1 file) in the same folder. This file imports
its loader, chunker, embeddings, Chroma search, and TESTS list.

Graph:
  contextualize -> route_question -+-> retrieve -> grade -+-> generate -> check_grounded -> END
                                   |        ^             |
                                   |        +-- rewrite <-+ (not relevant, retries left)
                                   |                      +-> fallback ("I don't know") -> END
                                   +-> direct_answer -> END

Run:  python agent_rag.py
"""
import time
from typing import TypedDict, List

import ollama
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

import ragFull as base

K = 3             # chunks retrieved per search
MAX_RETRIES = 2   # how many times the agent may rewrite the query
COLLECTION = None  # set in main()
QUICK_TEST = True  # True = test only questions 13-20 (the demo still runs)


# ---------------------------------------------------------------
# State: the shared data every node reads and updates
# ---------------------------------------------------------------
class AgentState(TypedDict):
    question: str          # what the user asked
    query: str             # the search query currently in use
    history: List[dict]    # earlier turns: {"q": ..., "a": ...}
    route: str             # "retrieve" or "direct"
    docs: List[dict]       # chunks from the latest search
    first_docs: List[dict]  # chunks from the very first search (plain RAG)
    relevant: bool         # did the grader say the chunks are useful
    attempts: int          # how many rewrites so far
    queries_tried: List[str]
    answer: str
    grounded: bool


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
def ask_llm(prompt):
    response = ollama.chat(
        model=base.CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"num_ctx": 8192, "temperature": 0},
    )
    text = response["message"]["content"]
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


def is_yes(text):
    cleaned = text.strip().lower().lstrip("*\"' ")
    return cleaned.startswith("yes")


def format_context(docs):
    context = ""
    for d in docs:
        context += "[" + d["source"] + ", page " + str(d["page"]) + "]\n"
        context += d["text"] + "\n\n"
    return context


def page_hit(docs, source, page):
    for d in docs:
        if d["source"] == source and d["page"] == page:
            return True
    return False


# ---------------------------------------------------------------
# Nodes: each one takes the state and returns the fields it changes
# ---------------------------------------------------------------
def contextualize(state):
    # Turn a follow-up like "what about the second one?" into a standalone question.
    history = state["history"]
    fresh = {"attempts": 0, "queries_tried": [], "docs": [], "first_docs": []}
    if len(history) == 0:
        fresh["query"] = state["question"]
        return fresh

    convo = ""
    for turn in history[-2:]:
        convo += "Q: " + turn["q"] + "\nA: " + turn["a"] + "\n"
    prompt = (
        "Conversation so far:\n" + convo + "\n"
        "New question: " + state["question"] + "\n\n"
        "Rewrite the new question so it makes sense on its own, using details "
        "from the conversation if needed. Output only the rewritten question."
    )
    fresh["query"] = ask_llm(prompt)
    return fresh


def route_question(state):
    # Default to searching the documents. Only skip retrieval for plain
    # greetings or thanks. (A model that decides "do I need the papers?"
    # skips retrieval on questions that sound like general knowledge.)
    if "?" in state["query"]:
        return {"route": "retrieve"}
    prompt = (
        "Is this message only a greeting, a thank-you, or small talk, with "
        "no question about any topic?\n"
        "Message: " + state["query"] + "\n"
        "Answer with one word: yes or no."
    )
    if is_yes(ask_llm(prompt)):
        return {"route": "direct"}
    return {"route": "retrieve"}


def direct_answer(state):
    answer = ask_llm(state["query"])
    history = state["history"] + [{"q": state["question"], "a": answer}]
    return {"answer": answer, "history": history}


def retrieve(state):
    docs = base.search_chroma(COLLECTION, state["query"], K)
    update = {
        "docs": docs,
        "queries_tried": state["queries_tried"] + [state["query"]],
    }
    if state["attempts"] == 0:
        update["first_docs"] = docs
    return update


def grade(state):
    prompt = (
        "Question: " + state["query"] + "\n\n"
        "Excerpts:\n" + format_context(state["docs"]) +
        "Do these excerpts contain information that helps answer the question?\n"
        "Answer with one word: yes or no."
    )
    return {"relevant": is_yes(ask_llm(prompt))}


def rewrite(state):
    tried = ""
    for q in state["queries_tried"]:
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


def generate(state):
    prompt = (
        "Answer the question using ONLY the context below. Be brief and "
        "mention which source and page the answer comes from. If the answer "
        "is not in the context, say \"I don't know.\"\n\n"
        "Context:\n" + format_context(state["docs"]) +
        "Question: " + state["question"] + "\nAnswer:"
    )
    answer = ask_llm(prompt)
    history = state["history"] + [{"q": state["question"], "a": answer}]
    return {"answer": answer, "history": history}


def check_grounded(state):
    prompt = (
        "Context:\n" + format_context(state["docs"]) +
        "Answer: " + state["answer"] + "\n\n"
        "Is every claim in the answer supported by the context?\n"
        "Answer with one word: yes or no."
    )
    return {"grounded": is_yes(ask_llm(prompt))}


def fallback(state):
    answer = "I don't know. I could not find this in the documents."
    history = state["history"] + [{"q": state["question"], "a": answer}]
    return {"answer": answer, "history": history, "grounded": True}


# ---------------------------------------------------------------
# Edges: which node runs next
# ---------------------------------------------------------------
def after_route(state):
    if state["route"] == "retrieve":
        return "retrieve"
    return "direct_answer"


def after_grade(state):
    if state["relevant"]:
        return "generate"
    if state["attempts"] < MAX_RETRIES:
        return "rewrite"
    return "fallback"


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("contextualize", contextualize)
    g.add_node("route_question", route_question)
    g.add_node("direct_answer", direct_answer)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("rewrite", rewrite)
    g.add_node("generate", generate)
    g.add_node("check_grounded", check_grounded)
    g.add_node("fallback", fallback)

    g.add_edge(START, "contextualize")
    g.add_edge("contextualize", "route_question")
    g.add_conditional_edges(
        "route_question", after_route,
        {"retrieve": "retrieve", "direct_answer": "direct_answer"},
    )
    g.add_edge("direct_answer", END)
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges(
        "grade", after_grade,
        {"generate": "generate", "rewrite": "rewrite", "fallback": "fallback"},
    )
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", "check_grounded")
    g.add_edge("check_grounded", END)
    g.add_edge("fallback", END)

    # The checkpointer saves state per thread_id, so follow-up questions
    # in the same thread remember earlier turns.
    return g.compile(checkpointer=MemorySaver())


def new_turn(question):
    return {
        "question": question, "query": question, "docs": [], "first_docs": [],
        "attempts": 0, "queries_tried": [],
    }


# ---------------------------------------------------------------
# Evaluation: plain RAG vs the agent on your TESTS list
# ---------------------------------------------------------------
def run_eval(graph, tests):
    plain_hits = 0
    agent_hits = 0
    total_rewrites = 0
    idk_count = 0
    ungrounded = 0
    skipped = 0   # questions the router answered without searching
    start = time.time()

    for i in range(len(tests)):
        question = tests[i][0]
        source = tests[i][1]
        page = tests[i][2]

        turn = new_turn(question)
        turn["history"] = []
        config = {"configurable": {"thread_id": "eval-" + str(i)}}
        result = graph.invoke(turn, config=config)

        plain = page_hit(result["first_docs"], source, page)
        agent = page_hit(result["docs"], source, page)
        if plain:
            plain_hits += 1
        if agent:
            agent_hits += 1
        total_rewrites += result["attempts"]
        if result["answer"].startswith("I don't know"):
            idk_count += 1
        if not result.get("grounded", True):
            ungrounded += 1

        if result["route"] == "direct":
            skipped += 1
        print("Q" + str(i + 1), "route:", result["route"], "| plain:", plain,
              "| agent:", agent, "| rewrites:", result["attempts"])

    n = len(tests)
    print("\n=== Plain RAG vs agent (top-" + str(K) + " hit rate) ===")
    print("plain RAG (first search only):", round(plain_hits / n * 100, 1), "%")
    print("agent (after grade/rewrite):  ", round(agent_hits / n * 100, 1), "%")
    print("skipped retrieval (router):   ", skipped, "of", n)
    print("average rewrites per question:", round(total_rewrites / n, 2))
    print("answered 'I don't know':      ", idk_count, "of", n)
    print("answers flagged not grounded: ", ungrounded, "of", n)
    print("time:", round(time.time() - start, 1), "s")


def main():
    global COLLECTION
    docs_pages = base.load_all_pdfs("docs")
    chunks = base.build_chunks(docs_pages, 800, 100)
    embeddings = base.get_embeddings(chunks, 800)
    COLLECTION = base.build_chroma(chunks, embeddings)

    graph = build_graph()

    print("\n=== Multi-turn demo (checkpointing) ===")
    config = {"configurable": {"thread_id": "demo"}}
    first = new_turn("How many products did the Study 2 deployment cover?")
    first["history"] = []
    r1 = graph.invoke(first, config=config)
    print("Q1:", first["question"])
    print("A1:", r1["answer"])

    second = new_turn("And how long did the first study run?")
    # no "history" key here: the checkpointer restores it from turn 1
    r2 = graph.invoke(second, config=config)
    print("Q2:", second["question"])
    print("Standalone query used:", r2["queries_tried"][0] if r2["queries_tried"] else "(none)")
    print("A2:", r2["answer"])

    print("\n=== Evaluation ===")
    tests = base.TESTS
    if QUICK_TEST:
        tests = base.TESTS[12:]   # only questions 13-20 (the ones that missed)
    run_eval(graph, tests)


if __name__ == "__main__":
    main()