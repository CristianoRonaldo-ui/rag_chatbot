"""Scoring rules for the evaluation. Pure Python, so they can be tested without an API key."""

import re

IDK_PHRASE = "i don't know"

# "(Paper1.pdf, p. 3; Paper2.pdf, p. 5)", or the older "(papers/Paper1.pdf:7192)" and "(source:5080)"
CITATION = re.compile(r"\([^()]*(?:\.pdf|source:)[^()]*\)|\S+\.pdf(?::\d+|,? pp?\. ?\d+(?:[-\u2013]\d+)?)?", re.IGNORECASE)


def normalize(text):
    """Lowercase, unify apostrophes, drop thousands separators, collapse whitespace."""
    text = text.lower().replace("\u2019", "'")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)   # "5,000" -> "5000"
    return re.sub(r"\s+", " ", text).strip()


def strip_citations(text):
    """Remove source citations, whose character offsets could match a numeric keyword."""
    return CITATION.sub(" ", text)


def contains_keyword(text, keyword):
    """True if the keyword appears in the text as a whole number or at the start of a word.

    Numbers must match completely: "0.90" accepts "0.900" but not "0.908" or "10.90".
    Words may have a suffix ("memoriz" accepts "memorizing"), but "normal" does not
    match inside "lognormal".
    """
    text, keyword = normalize(text), normalize(keyword)
    if not keyword[0].isdigit():
        return re.search(r"(?<!\w)" + re.escape(keyword), text) is not None
    trailing_zeros = "0*" if re.fullmatch(r"\d+\.\d+", keyword) else ""
    pattern = r"(?<![\d.])" + re.escape(keyword) + trailing_zeros + r"(?!\d|\.\d)"
    return re.search(pattern, text) is not None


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
    text = strip_citations(answer)
    return all(
        any(contains_keyword(text, option) for option in group)
        for group in item["must_include"]
    )


def abstained(answer):
    """True if the bot refused with the phrase required by the prompt."""
    return IDK_PHRASE in normalize(answer)
