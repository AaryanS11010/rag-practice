import json
import time

import chromadb
import ollama
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from ragp1 import search_chroma, CHAT_MODEL, TESTS

HF_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
K = 3
MAX_NEW_TOKENS = 300
NUM_QUESTIONS = 10    # how many TESTS questions to compare (use len(TESTS) for all 20)

EXPECTED = {
    1: "100K",
}

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("docs_800")


# build_prompt: makes the same grounded prompt for both models
def build_prompt(question, docs):
    context = ""
    for d in docs:
        context += "[" + d["source"] + ", page " + str(d["page"]) + "]\n"
        context += d["text"] + "\n\n"
    return (
        "Answer the question using ONLY the context below. "
        "If the answer is not in the context, say \"I don't know.\"\n\n"
        "Context:\n" + context + "Question: " + question + "\nAnswer:"
    )


# ask_ollama: gets an answer from the Ollama model
def ask_ollama(prompt):
    response = ollama.chat(
        model = CHAT_MODEL,
        messages = [{"role": "user", "content": prompt}],
        options = {"num_ctx": 8192, "temperature": 0}
    )
    text = response["message"]["content"]
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


# load_hf_model: downloads (first time) and loads the Hugging Face model and tokenizer
def load_hf_model():
    if torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float16
    else:
        device = "cpu"
        dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
    model = AutoModelForCausalLM.from_pretrained(HF_MODEL, torch_dtype = dtype)
    model.to(device)
    model.eval()
    return tokenizer, model, device


# ask_hf: gets an answer from the Hugging Face model (no randomness, so runs are repeatable)
def ask_hf(tokenizer, model, device, prompt):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize = False,
                                         add_generation_prompt = True)
    inputs = tokenizer(text, return_tensors = "pt").to(device)

    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens = MAX_NEW_TOKENS,
                                do_sample = False)

    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens = True).strip()


# is_idk: True if the answer says the model does not know
def is_idk(answer):
    return answer.lower().startswith("i don't know")


# contains_expected: True if the answer has the expected text (or if none is set for this question)
def contains_expected(question_number, answer):
    if question_number not in EXPECTED:
        return None
    return EXPECTED[question_number].lower() in answer.lower()


# run_comparison: answers each question with both models and records answer, time, and checks
def run_comparison():
    print("Loading Hugging Face model", HF_MODEL, "...")
    tokenizer, model, device = load_hf_model()
    print("Loaded on", device)

    rows = []
    n = min(NUM_QUESTIONS, len(TESTS))

    for i in range(n):
        question = TESTS[i][0]
        docs = search_chroma(collection, question, K)
        prompt = build_prompt(question, docs)

        t0 = time.time()
        ans_a = ask_ollama(prompt)
        time_a = time.time() - t0

        t0 = time.time()
        ans_b = ask_hf(tokenizer, model, device, prompt)
        time_b = time.time() - t0

        rows.append({
            "number": i + 1,
            "question": question,
            "ollama_answer": ans_a,
            "hf_answer": ans_b,
            "ollama_seconds": round(time_a, 1),
            "hf_seconds": round(time_b, 1),
            "ollama_has_expected": contains_expected(i + 1, ans_a),
            "hf_has_expected": contains_expected(i + 1, ans_b),
        })
        print("done", i + 1, "of", n)

    return rows


# print_side_by_side: shows each question with both answers
def print_side_by_side(rows):
    for r in rows:
        print("\n" + "=" * 70)
        print("Q" + str(r["number"]) + ": " + r["question"])
        print("-" * 70)
        print("OLLAMA (" + CHAT_MODEL + ", " + str(r["ollama_seconds"]) + "s):")
        print(r["ollama_answer"])
        print("-" * 70)
        print("HUGGING FACE (" + HF_MODEL + ", " + str(r["hf_seconds"]) + "s):")
        print(r["hf_answer"])


# print_summary: totals for time, "I don't know" answers, and the optional expected-text check
def print_summary(rows):
    n = len(rows)
    time_a = 0
    time_b = 0
    idk_a = 0
    idk_b = 0
    checked = 0
    right_a = 0
    right_b = 0

    for r in rows:
        time_a += r["ollama_seconds"]
        time_b += r["hf_seconds"]
        if is_idk(r["ollama_answer"]):
            idk_a += 1
        if is_idk(r["hf_answer"]):
            idk_b += 1
        if r["ollama_has_expected"] is not None:
            checked += 1
            if r["ollama_has_expected"]:
                right_a += 1
            if r["hf_has_expected"]:
                right_b += 1

    print("\n" + "=" * 70)
    print("SUMMARY over", n, "questions (same retrieved chunks for both)")
    print("                      Ollama    Hugging Face")
    print("average seconds:      ", round(time_a / n, 1), "     ", round(time_b / n, 1))
    print("said 'I don't know':  ", idk_a, "         ", idk_b)
    if checked > 0:
        print("had expected text:    ", right_a, "of", checked, "   ", right_b, "of", checked)
    print("Read the answers above too. A keyword check cannot judge quality.")


# main: runs the comparison, prints it, and saves compare_results.json
def main():
    rows = run_comparison()
    print_side_by_side(rows)
    print_summary(rows)

    f = open("compare_results.json", "w")
    json.dump(rows, f, indent = 2)
    f.close()
    print("Saved to compare_results.json")


if __name__ == "__main__":
    main()