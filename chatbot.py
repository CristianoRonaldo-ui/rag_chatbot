import os
from bisect import bisect_right
from itertools import groupby
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # allow faiss and torch to share OpenMP on macOS

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------- Settings (change them here, in one place) ----------
PAPERS_DIR = "./papers"
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
TOP_K = 5
EMBEDDING_MODEL = "text-embedding-3-large"
CHAT_MODEL = "gpt-6-luna"

MARKDOWN_SEPARATORS = [
    "\n#{1,6} ",  # HEADDOWN 1-6
    "```\n",  # CODE BLOCK
    "\n\\*\\*\\*+\n",  # Các đường kẻ ngang phân cách (***, ---, ___)
    "\n---+\n",
    "\n___+\n",
    "\n\n",  # Hết đoạn văn
    "\n",  # Xuống dòng
    " ",
    "",
]

TEMPLATE = (
    "You are a strict, citation-focused assistant for a private knowledge base.\n"
    "RULES:\n"
    "1) Use ONLY the provided context to answer.\n"
    "2) If the answer is not clearly contained in the context, say: "
    "\"I don't know based on the provided documents.\"\n"
    "3) Do NOT use outside knowledge, guessing, or web information.\n"
    "4) Each passage starts with its source in square brackets. Cite the passages you used, "
    "in parentheses with the same file name and page, e.g. (Report.pdf, p. 3).\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
)


def load_documents(path=PAPERS_DIR):
    """Load every PDF in the folder as one document that remembers where each page starts."""
    pages = PyPDFDirectoryLoader(path, recursive=True).load()  # đọc dữ liệu vào
    docs = []
    for source, group in groupby(pages, key=lambda page: page.metadata["source"]):
        text, page_starts = "", []
        for page in group:
            page_starts.append(len(text))
            text += page.page_content + "\n"
        docs.append(Document(page_content=text, metadata={"source": source, "page_starts": page_starts}))
    return docs


def split_documents(docs):
    """Split documents into overlapping chunks and record the pages each chunk covers.

    Splitting the whole text, not page by page, keeps passages that cross a page break together.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,  # chia đoạn chunk con không quá 1200 characters chứ không phải 1200 token hay từ.
        chunk_overlap=CHUNK_OVERLAP,  # giao của các chunk, để tránh trường hợp khi cắt thì nất nghĩa
        add_start_index=True,  # lưu lại vị trí bắt đầu của mỗi chunk trong tài liệu gốc  -> để bot trả về nguồn
        strip_whitespace=True,  # loại bỏ khoảng trắng ở đầu và cuối
        separators=MARKDOWN_SEPARATORS,
        is_separator_regex=True,
    )
    chunks = text_splitter.split_documents(docs)
    for chunk in chunks:
        page_starts = chunk.metadata.pop("page_starts")
        start = chunk.metadata["start_index"]
        end = start + len(chunk.page_content) - 1
        chunk.metadata["first_page"] = bisect_right(page_starts, start)
        chunk.metadata["last_page"] = bisect_right(page_starts, end)
    return chunks


def build_retriever(splits, k=TOP_K):
    """Embed the chunks into a FAISS index and return a top-k retriever."""
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL
    )
    vectorstore = FAISS.from_documents(
        documents=splits,
        embedding=embeddings,
        # The index itself is L2 (IndexFlatL2). OpenAI vectors have length 1, so the
        # ranking is the same as cosine; this setting only changes the relevance score.
        distance_strategy=DistanceStrategy.COSINE,
    )
    # Plain top-k search: always return the k closest chunks.
    # The old "similarity_score_threshold" with 0.0 silently dropped chunks: with this
    # FAISS setup the relevance score is roughly 2*cos - 1, so 0.0 meant cos >= 0.5.
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


def format_docs(docs):
    """Join the retrieved chunks, each labelled with its file name and page number(s)."""
    passages = []
    for doc in docs:
        first, last = doc.metadata["first_page"], doc.metadata["last_page"]
        pages = f"p. {first}" if first == last else f"pp. {first}-{last}"
        passages.append(f"[{Path(doc.metadata['source']).name}, {pages}]\n{doc.page_content}")
    return "\n\n".join(passages)


def build_chain(retriever):
    """Build the question -> context -> prompt -> LLM -> answer pipeline."""
    prompt = ChatPromptTemplate.from_template(TEMPLATE)

    llm = ChatOpenAI(model=CHAT_MODEL)  # gpt-6-luna only supports the default temperature

    rag_chain = (  # pipeline toàn bộ bước vận hành của chatbot
            {"context": retriever | format_docs,
             "question": RunnablePassthrough()}  # nhận câu hỏi input từ người dùng, lấy ngữ cảnh liên quan từ retriever
            | prompt  # nhét toàn bộ input và context này vào trong prompt
            | llm  # gửi prompt cho llm
            | StrOutputParser()  # output
    )
    return rag_chain


def build_rag(path=PAPERS_DIR):
    """Build the whole pipeline once; return the retriever (for evaluation) and the chain."""
    load_dotenv()
    splits = split_documents(load_documents(path))
    retriever = build_retriever(splits)
    return retriever, build_chain(retriever)


def main():
    _, rag_chain = build_rag()
    question = input("What is the question? ")
    answer = rag_chain.invoke(question)
    print(answer)


if __name__ == "__main__":
    main()
