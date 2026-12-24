# RAG Chatbot

A retrieval-augmented generation (RAG) chatbot that answers questions **only** from your own documents, with source citations. Built with LangChain, FAISS and OpenAI, and measured with a hand-written evaluation set.

## How it works

1. **Load:** `PyPDFDirectoryLoader` reads every PDF in `papers/`. The pages are joined, and the position where each page starts is kept.
2. **Split:** `RecursiveCharacterTextSplitter` cuts the text into ~1,200-character chunks with 200 characters of overlap, and records the page(s) each chunk covers.
3. **Embed & index:** chunks are embedded with `text-embedding-3-large` and stored in a FAISS index that compares them by L2 distance. OpenAI embeddings have length 1, so this ranks chunks in the same order as cosine similarity.
4. **Retrieve:** the 5 chunks closest to the question are returned.
5. **Generate:** `gpt-6-luna` answers using only the retrieved context, where each chunk is labelled with its file and page, and cites them as `(file.pdf, p. 3)`. If the answer is not in the context, it must reply *"I don't know based on the provided documents."*

## Tech stack

- Python 3.12
- LangChain (`langchain-core`, `langchain-community`, `langchain-text-splitters`, `langchain-openai`)
- FAISS (`faiss-cpu`)
- pypdf (PDF parsing)
- OpenAI embeddings and chat model

## Project structure

```
rag-chatbot/
├── chatbot.py              # the RAG pipeline (load -> split -> embed -> retrieve -> generate)
├── evaluate.py             # runs the evaluation set and reports the metrics
├── grading.py              # scoring rules used by evaluate.py
├── tests/                  # tests for scoring and page citations (no API key needed)
├── eval/
│   ├── questions.json      # 27 hand-written questions with expected evidence and keywords
│   ├── results.json        # results with plain top-5 retrieval (current setup)
│   └── results_threshold.json  # results with the old score-threshold retriever
├── papers/                 # the documents the chatbot answers from
├── requirements.txt        # pinned dependency versions
├── requirements-dev.txt    # pytest
└── .env                    # your OpenAI API key (not committed)
```

## Getting started

```bash
git clone https://github.com/CristianoRonaldo-ui/rag_chatbot.git
cd rag_chatbot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your-api-key-here
```

Ask a question:

```bash
python chatbot.py
```

Run the evaluation:

```bash
python evaluate.py
```

Run the tests (no API key needed):

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Example

```text
What is the question? At n = 10, what coverage does the percentile interval reach for normal data?
For normal data at \(n=10\), the percentile interval’s coverage is **0.900** (Paper1_Bootstrap_Confidence_Intervals.pdf, p. 3).
```

```text
What is the question? Who won the 2022 FIFA World Cup?
I don't know based on the provided documents.
```

## Sample data

`papers/` contains two short **synthetic** research papers, written for this project so that the model cannot have seen them during training. Any correct answer must therefore come from retrieval, not from the model's memory.

- *When Does the Bootstrap Help?* (confidence-interval coverage, Monte Carlo study)
- *Memorize or Average?* (how label noise degrades seven classifiers)

## Evaluation

`eval/questions.json` holds 27 hand-written questions:

| Type | Count | What it tests |
|---|---|---|
| Answerable, from the bootstrap paper | 11 | retrieval and answer quality |
| Answerable, from the label-noise paper | 11 | retrieval and answer quality |
| Unanswerable (not in either paper) | 5 | whether the bot refuses instead of making something up |

Each answerable question lists an **evidence phrase** copied from the paper and the **keywords** a correct answer must contain.

| Metric | Definition |
|---|---|
| Retrieval hit rate @5 | share of answerable questions where a retrieved chunk from the right paper contains the evidence |
| Answer accuracy | share of answerable questions whose answer contains every required keyword (numbers must match in full, citations are ignored) |
| False refusals | answerable questions where the bot said "I don't know" |
| Abstention rate | share of unanswerable questions where the bot correctly said "I don't know" |

### Results

| Retriever | Model | Hit rate @5 | Answer accuracy | False refusals | Abstention |
|---|---|---|---|---|---|
| `similarity_score_threshold`, threshold 0.0 (original) | `gpt-5-mini` | 95.5% (21/22) | 95.5% (21/22) | 1 | 100% (5/5) |
| Plain top-5 `similarity` | `gpt-5-mini` | 100% (22/22) | 100% (22/22) | 0 | 100% (5/5) |
| Plain top-5 `similarity` | `gpt-6-luna` | 100% (22/22) | 100% (22/22) | 0 | 100% (5/5) |
| **Plain top-5 `similarity`, page citations (current)** | **`gpt-6-luna`** | **95.5% (21/22)** | **100% (22/22)** | **0** | **100% (5/5)** |

Page citations needed a new PDF loader (`pypdf` instead of `unstructured`), which changed the chunks. For one question (`b10`) the evidence chunk now ranks 7th, just outside the top 5. The model still answered correctly from other passages, but cited the wrong pages.

OpenAI shut down `gpt-5-mini` on 11 December 2026, so the chatbot now uses `gpt-6-luna`. The first two rows can no longer be reproduced.

### What the evaluation uncovered

The original retriever used `search_type="similarity_score_threshold"` with `score_threshold=0.0`, which looks like "keep everything". It was not. FAISS returns the squared L2 distance, `2 − 2·cos` for these vectors, and LangChain computes the score as `1 − distance`. The relevance score is therefore roughly `2·cos − 1`, so a threshold of 0.0 silently required a cosine similarity of about 0.5, and LangChain warned that scores fell outside 0–1.

Two consequences only showed up once retrieval was measured on its own:

1. **A false refusal.** For one answerable question, every chunk was filtered out, including the one with the answer, so the model correctly said "I don't know". The model was not the problem; the retriever was.
2. **A misleading abstention score.** Three of the five unanswerable questions received **zero** chunks, so the 100% abstention rate mostly measured the filter, not the model.

After switching to plain top-5 retrieval, every question receives 5 chunks. Abstention stayed at 100%, and this time it means the model read related context and still refused to make up an answer.

### Limitations

- **Small and easy test set.** 27 questions written by someone who had read the papers, often using wording close to the source text, which makes retrieval easier. Five unanswerable questions is too few for strong claims.
- **Answers vary between runs.** `gpt-6-luna` does not support `temperature=0`, and each result comes from a single run.
- **Keyword grading.** An answer that contains the right number passes, even if the surrounding explanation is wrong.
- **Citations are not graded.** Every chunk is labelled with its file and page number, but `evaluate.py` does not check the cited page. A one-off check against the PDFs found the evidence on a cited page for 21 of 22 answers.
- **No index caching.** The FAISS index is rebuilt (and the documents re-embedded) on every run.

## What I learned

- **Measure retrieval and generation separately.** Grading only the final answer would have hidden that the one failure came from the retriever.
- **A perfect score can be misleading.** 100% abstention looked great until I checked how many chunks each unanswerable question actually received.
- **Read library warnings.** The "relevance scores must be between 0 and 1" warning pointed straight at the bug.
- **Change one thing at a time.** Keeping the old results file and changing only the retriever made the before/after comparison fair.
- **Refactor before evaluating.** Splitting the script into functions with a `__main__` guard let the evaluation import the pipeline without triggering `input()`.
- **Pin versions.** LangChain changes quickly, so every dependency is pinned.