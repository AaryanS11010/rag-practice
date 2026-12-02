import unicodedata

import chromadb

from ragp1 import search_chroma, TESTS
from hybrid import hybrid_search

KS = [3, 5]    # how many chunks to retrieve in each comparison

# question number (starting at 1) -> text that a chunk must contain to hold the answer
PHRASES = {
    1: "100K products",                # Study 2 covers approximately 100K products (ragTest3 p.4)
    4: "H=64",                         # lookback length (ragTest3 p.9)
    10: "Consequently",                # end of Proposition 3.2: kappa(A_0) = kappa(A), kappa(A_1) = 1 (ragTest4 p.9)
    14: "between 0.07 and 0.33",       # EnSF KL plateau range (ragTest4 p.24)
    19: "positive integer q",          # Lemma 3.3 Galerkin condition (ragTest.pdf p.20)
}

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("docs_800")


# normalize: keeps only lowercase letters and digits so matching ignores spacing and punctuation
def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    out = ""
    for ch in text:
        if ch.isalnum():
            out += ch
    return out


# page_hit: True if any chunk comes from the expected file and page
def page_hit(docs, source, page):
    for d in docs:
        if d["source"] == source and d["page"] == page:
            return True
    return False


# phrase_hit: True if any chunk contains the phrase that holds the answer
def phrase_hit(docs, phrase):
    p = normalize(phrase)
    for d in docs:
        if p in normalize(d["text"]):
            return True
    return False


# run_search: runs one search function on every test and records both hit types
def run_search(search_fn, k):
    rows = []
    for i in range(len(TESTS)):
        question = TESTS[i][0]
        docs = search_fn(collection, question, k)
        row = {"page": page_hit(docs, TESTS[i][1], TESTS[i][2]), "phrase": None}
        if (i + 1) in PHRASES:
            row["phrase"] = phrase_hit(docs, PHRASES[i + 1])
        rows.append(row)
    return rows


# count: totals page hits and phrase hits for one set of rows
def count(rows):
    page = 0
    phrase = 0
    checked = 0
    for r in rows:
        if r["page"]:
            page += 1
        if r["phrase"] is not None:
            checked += 1
            if r["phrase"]:
                phrase += 1
    return page, phrase, checked


# main: compares vector and hybrid search at each k and lists the questions where they differ
def main():
    for k in KS:
        vec_rows = run_search(search_chroma, k)
        hyb_rows = run_search(hybrid_search, k)

        v_page, v_phrase, checked = count(vec_rows)
        h_page, h_phrase, _ = count(hyb_rows)
        n = len(TESTS)

        print("\n=== top-" + str(k) + " ===")
        print("                      vector   hybrid")
        print("page hit rate:       ", round(v_page / n * 100, 1), "   ", round(h_page / n * 100, 1))
        print("answer-text hits:    ", v_phrase, "of", checked, "    ", h_phrase, "of", checked)

        print("where they differ:")
        any_diff = False
        for i in range(n):
            v = vec_rows[i]
            h = hyb_rows[i]
            if v["page"] != h["page"] or v["phrase"] != h["phrase"]:
                any_diff = True
                print("  Q" + str(i + 1), "| vector page:", v["page"], "phrase:", v["phrase"],
                      "| hybrid page:", h["page"], "phrase:", h["phrase"])
        if not any_diff:
            print("  (none)")


if __name__ == "__main__":
    main()