import json
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from pypdf import PdfReader

import chatbot
from grading import retrieval_hit

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def chunks():
    return chatbot.split_documents(chatbot.load_documents(str(ROOT / "papers")))


def chunk(text, name, first, last):
    return Document(page_content=text, metadata={"source": f"papers/{name}", "first_page": first, "last_page": last})


def test_format_docs_labels_each_chunk_with_file_and_pages():
    docs = [chunk("first", "A.pdf", 1, 1), chunk("second", "B.pdf", 4, 5)]
    assert chatbot.format_docs(docs) == "[A.pdf, p. 1]\nfirst\n\n[B.pdf, pp. 4-5]\nsecond"


def test_chunk_pages_match_the_pdf(chunks):
    """The first and last line of every chunk must really be on the recorded pages."""
    readers = {path.name: PdfReader(path) for path in (ROOT / "papers").glob("*.pdf")}
    assert chunks
    for c in chunks:
        pages = readers[Path(c.metadata["source"]).name].pages
        lines = c.page_content.splitlines()
        assert lines[0] in pages[c.metadata["first_page"] - 1].extract_text()
        assert lines[-1] in pages[c.metadata["last_page"] - 1].extract_text()


def test_evidence_survives_splitting(chunks):
    items = json.loads((ROOT / "eval/questions.json").read_text(encoding="utf-8"))
    answerable = [item for item in items if item["source"]]
    assert answerable
    assert [item["id"] for item in answerable if not retrieval_hit(chunks, item)] == []


def test_prompt_sent_to_the_model_contains_page_labels(monkeypatch):
    seen = []

    def fake_llm(prompt):
        seen.append(prompt.to_string())
        return "ok"

    monkeypatch.setattr(chatbot, "ChatOpenAI", lambda **kwargs: RunnableLambda(fake_llm))
    doc = chunk("Coverage is 0.900.", "A.pdf", 3, 3)
    chain = chatbot.build_chain(RunnableLambda(lambda question: [doc]))

    assert chain.invoke("What is the coverage?") == "ok"
    assert "[A.pdf, p. 3]\nCoverage is 0.900." in seen[0]
    assert "What is the coverage?" in seen[0]
