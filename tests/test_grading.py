from types import SimpleNamespace

import pytest

from grading import abstained, answer_correct, contains_keyword, normalize, retrieval_hit

CITATION = "(papers/Paper1_Bootstrap_Confidence_Intervals.pdf:7192)"


def item(*groups):
    return {"must_include": [list(group) for group in groups]}


@pytest.mark.parametrize("text, keyword", [
    ("coverage is 0.900 at n = 10", "0.90"),
    ("coverage is 0.90.", "0.90"),
    ("about 90% coverage", "90%"),
    ("they drew 5,000 samples", "5000"),
    ("n = 200.", "200"),
    ("the model starts memorizing labels", "memoriz"),
    ("Student\u2019s t interval", "student"),
])
def test_keyword_accepted(text, keyword):
    assert contains_keyword(text, keyword)


@pytest.mark.parametrize("text, keyword", [
    ("coverage is 0.908", "0.90"),
    ("the value is 0.013", "0.01"),
    ("the value is 12.13", "2.13"),
    ("they compared 17 classifiers", "7"),
    ("section 7.2", "7"),
    ("they drew 15,000 samples", "5000"),
    ("only the lognormal population", "normal"),
])
def test_keyword_rejected(text, keyword):
    assert not contains_keyword(text, keyword)


@pytest.mark.parametrize("citation", [
    CITATION,
    "(papers/A.pdf:7; papers/B.pdf:7)",
    "(source:7)",
    "papers/A.pdf:7",
    "(A.pdf, p. 7)",
    "(A.pdf, p. 7; B.pdf, p. 7)",
    "[A.pdf, p. 7]",
    "A.pdf, p. 7",
    "A.pdf, pp. 6-7",
])
def test_numbers_in_citations_do_not_count(citation):
    assert not answer_correct(f"They compared five classifiers {citation}.", item(["seven", "7"]))


def test_correct_answer_with_citation():
    assert answer_correct(f"They compared 7 classifiers {CITATION}.", item(["seven", "7"]))


def test_every_keyword_group_is_required():
    groups = item(["wine"], ["digits"])
    assert answer_correct("Wine and Digits", groups)
    assert not answer_correct("Wine only", groups)


def test_abstained_handles_curly_apostrophe():
    assert abstained("I don\u2019t know based on the provided documents.")
    assert not abstained("The answer is 0.90.")


def test_retrieval_hit_needs_the_right_paper():
    question = {"source": "A.pdf", "evidence_any": ["5,000 samples"]}
    text = "We drew 5,000\nsamples per setting."
    right = SimpleNamespace(page_content=text, metadata={"source": "papers/A.pdf"})
    wrong = SimpleNamespace(page_content=text, metadata={"source": "papers/B.pdf"})
    assert retrieval_hit([wrong, right], question)
    assert not retrieval_hit([wrong], question)


def test_normalize():
    assert normalize("  5,000\n Samples ") == "5000 samples"
