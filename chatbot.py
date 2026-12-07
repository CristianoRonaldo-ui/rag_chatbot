import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # allow faiss and torch to share OpenMP on macOS

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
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
CHAT_MODEL = "gpt-5-mini"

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
    "4) If applicable, cite sources as (source:page) using the metadata.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
)


def load_documents(path=PAPERS_DIR):
    """Load every PDF in the folder."""
    loader = DirectoryLoader(
        path=path,
        glob="**/*.pdf",
        loader_cls=UnstructuredFileLoader,
        # UnstructuredFileLoader trong Langchain là class dùng để đọc data từ các loại file khác nhau: pdf, docs, excel, powerpoint,
        show_progress=True,
        use_multithreading=True,
    )
    return loader.load()  # đọc dữ liệu vào


def split_documents(docs):
    """Split documents into overlapping chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,  # chia đoạn chunk con không quá 1200 characters chứ không phải 1200 token hay từ.
        chunk_overlap=CHUNK_OVERLAP,  # giao của các chunk, để tránh trường hợp khi cắt thì nất nghĩa
        add_start_index=True,  # lưu lại vị trí bắt đầu của mỗi chunk trong tài liệu gốc  -> để bot trả về nguồn
        strip_whitespace=True,  # loại bỏ khoảng trắng ở đầu và cuối
        separators=MARKDOWN_SEPARATORS,
        is_separator_regex=True,
    )
    return text_splitter.split_documents(docs)


def build_retriever(splits, k=TOP_K):
    """Embed the chunks into a FAISS index and return a top-k retriever."""
    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL
    )
    vectorstore = FAISS.from_documents(
        documents=splits,
        embedding=embeddings,
        distance_strategy=DistanceStrategy.COSINE,
    )
    # Plain top-k search: always return the k closest chunks.
    # The old "similarity_score_threshold" with 0.0 silently dropped chunks: with this
    # FAISS setup the relevance score is roughly 2*cos - 1, so 0.0 meant cos >= 0.5.
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


def build_chain(retriever):
    """Build the question -> context -> prompt -> LLM -> answer pipeline."""
    prompt = ChatPromptTemplate.from_template(TEMPLATE)

    llm = ChatOpenAI(
        model=CHAT_MODEL,
        temperature=0,  # mức độ ngẫu nhiên trong câu trloi của model, càng cao thì càng sáng tạo
    )

    rag_chain = (  # pipeline toàn bộ bước vận hành của chatbot
            {"context": retriever,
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
