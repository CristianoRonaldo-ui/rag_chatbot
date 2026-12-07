"""Evaluate the RAG chatbot on a hand-written question set.

Metrics:
- retrieval hit rate @k: did any retrieved chunk from the right paper contain the evidence?
- answer accuracy: does the answer contain every required keyword group?
- false refusals: answerable questions where the bot said "I don't know"
- abstention rate: unanswerable questions where the bot correctly said "I don't know"
"""

import json
import re

from chatbot import TOP_K, build_rag

QUESTIONS_PATH = "eval/questions.json"
RESULTS_PATH = "eval/results.json"
IDK_PHRASE = "i don't know"


def normalize(text):
    """Lowercase, unify apostrophes, drop thousands separators, collapse whitespace."""
    text = text.lower().replace("\u2019", "'")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)   # "5,000" -> "5000"
    return re.sub(r"\s+", " ", text).strip()


def retrieval_hit(docs, item):
    """True if a retrieved chunk from the expected paper contains any evidence phrase."""
    for doc in docs:
        if not doc.metadata.get("source", "").endswith(item["source"]):
            continue
        content = normalize(doc.page_content)
        if any(normalize(phrase) in content for phrase in item["evidence_any"]):
            return True
    return False


def answer_correct(answer, item):
    """True if every keyword group has at least one accepted spelling in the answer."""
    text = normalize(answer)
    return all(
        any(normalize(option) in text for option in group)
        for group in item["must_include"]
    )


def abstained(answer):
    """True if the bot refused with the phrase required by the prompt."""
    return IDK_PHRASE in normalize(answer)


def evaluate(items, retriever, chain):
    """Run every question through the retriever and the full chain, and score it."""
    results = []
    for i, item in enumerate(items, start=1):
        docs = retriever.invoke(item["question"])
        answer = chain.invoke(item["question"])
        row = {
            "id": item["id"],
            "question": item["question"],
            "answer": answer,
            "answerable": item["source"] is not None,
            "abstained": abstained(answer),
            "retrieved_sources": [d.metadata.get("source", "") for d in docs],
        }
        if row["answerable"]:
            row["retrieval_hit"] = retrieval_hit(docs, item)
            row["correct"] = answer_correct(answer, item) and not row["abstained"]
        print(f"[{i:2}/{len(items)}] {item['id']} done")
        results.append(row)
    return results


def summarize(results):
    """Turn per-question results into the four headline numbers."""
    answerable = [r for r in results if r["answerable"]]
    unanswerable = [r for r in results if not r["answerable"]]
    return {
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "retrieval_hit_rate": sum(r["retrieval_hit"] for r in answerable) / len(answerable),
        "answer_accuracy": sum(r["correct"] for r in answerable) / len(answerable),
        "false_refusals": sum(r["abstained"] for r in answerable),
        "abstention_rate": sum(r["abstained"] for r in unanswerable) / len(unanswerable),
    }


def print_report(summary, results):
    print("\n=== Summary ===")
    print(f"Retrieval hit rate @{TOP_K} : {summary['retrieval_hit_rate']:.1%}")
    print(f"Answer accuracy        : {summary['answer_accuracy']:.1%} "
          f"(of {summary['n_answerable']} answerable)")
    print(f"False refusals         : {summary['false_refusals']}")
    print(f"Abstention rate        : {summary['abstention_rate']:.1%} "
          f"(of {summary['n_unanswerable']} unanswerable)")

    print("\n=== Questions to inspect ===")
    for r in results:
        failed = (r["answerable"] and not (r["correct"] and r["retrieval_hit"])) or \
                 (not r["answerable"] and not r["abstained"])
        if failed:
            hit = r.get("retrieval_hit", "-")
            print(f"- {r['id']} | retrieval_hit={hit} | answer: {r['answer'][:160]}")


def main():
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        items = json.load(f)

    retriever, chain = build_rag()
    results = evaluate(items, retriever, chain)
    summary = summarize(results)

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2, ensure_ascii=False)

    print_report(summary, results)
    print(f"\nFull results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()