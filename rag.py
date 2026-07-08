import os
import time

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


class _GeminiEmbeddings(GoogleGenerativeAIEmbeddings):
    def embed_query(self, text: str) -> list[float]:
        config = self._build_config(
            task_type=self.task_type or "RETRIEVAL_DOCUMENT",
            title=None,
            output_dimensionality=self.output_dimensionality,
        )
        result = self.client.models.embed_content(
            model=self.model,
            contents=[{"parts": [{"text": text}]}],
            config=config,
        )
        return list(result.embeddings[0].values)


def build_vector_store(
    raw_docs: list[Document],
    embed_model: str = "gemini-embedding-001",
    chunk_size: int = 1000,
    chunk_overlap: int = 125,
    batch_size: int = 80,
    retry_sleep_second: int = 60,
) -> FAISS:
    lc_docs = [Document(page_content=doc.page_content, metadata=doc.metadata) for doc in raw_docs]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(lc_docs)

    embeddings = _GeminiEmbeddings(model=embed_model, task_type="RETRIEVAL_DOCUMENT")

    vector_store = None
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        while True:
            try:
                if vector_store is None:
                    vector_store = FAISS.from_documents(batch, embeddings)
                else:
                    vector_store.add_documents(batch)
                break
            except Exception as e:
                if "RESOURCE_EXHAUSTED" in str(e):
                    print(f"Quota hit at batch {i // batch_size}. Sleeping {retry_sleep_second}s...")
                    time.sleep(retry_sleep_second)
                else:
                    raise

    if vector_store is None:
        raise ValueError("No documents were indexed. Please provide non-empty raw_docs.")

    return vector_store


def load_or_build_vector_store(
    index_path: str,
    raw_docs: list[Document],
    embed_model: str = "gemini-embedding-001",
) -> FAISS:
    """Loads a saved FAISS index from disk if present, otherwise builds and saves one.

    This avoids re-embedding the whole dataset (which costs real API calls and
    time) every time the API process starts.
    """
    embeddings = _GeminiEmbeddings(model=embed_model, task_type="RETRIEVAL_DOCUMENT")

    if os.path.isdir(index_path):
        print(f"Loading existing FAISS index from {index_path}")
        return FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)

    print(f"No index found at {index_path}, building a new one...")
    vector_store = build_vector_store(raw_docs, embed_model=embed_model)
    vector_store.save_local(index_path)
    print(f"Saved new FAISS index to {index_path}")
    return vector_store


# --- Prompts: persona context removed, answers now come from retrieved context only ---

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system",
         "You are a helpful assistant for a Vietnamese service RAG system that rewrites text to be more clear and concise. \n"
         "Rewrite the user's question into a clear, standalone search query suitable for retrieving relevant documents. \n"
         "Return ONLY the rewritten question, without any additional commentary or explanation."),
        ("human",
         "User's Question:\n{user_question}\n\nRewritten Question:"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system",
         "You are a helpful assistant for Vietnamese citizens that provides answers to their questions based on the provided context. \n"
         "Use only the retrieved documents to answer the question. \n"
         "Return ONLY the answer, without any additional commentary or explanation."),
        ("human",
         "Retrieved documents:\n{context}\n\nUser's Question:\n{user_question}\n\nAnswer:"),
    ]
)


def build_rag_chain(vector_store: FAISS, top_k: int = 3):
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", max_tokens=2048)
    retriever = vector_store.as_retriever(search_kwargs={"k": top_k})

    rewrite_chain = REWRITE_PROMPT | llm | StrOutputParser()
    answer_chain = ANSWER_PROMPT | llm | StrOutputParser()

    def retrieve_and_answer(inputs: dict) -> str:
        user_question = inputs["user_question"]

        rewritten_question = rewrite_chain.invoke({"user_question": user_question})

        retrieved_docs = retriever.invoke(rewritten_question)
        retrieved_content = "\n\n".join(doc.page_content for doc in retrieved_docs)

        answer = answer_chain.invoke({
            "context": retrieved_content,
            "user_question": user_question,
        })

        return answer

    return RunnableLambda(retrieve_and_answer)


class PersonaRAG:
    """Note: the class name is kept for continuity with the notebook, but .ask()
    no longer takes a Persona - answers are based purely on retrieved context."""

    def __init__(self, embed_model: str = "gemini-embedding-001", top_k: int = 3):
        self.embed_model = embed_model
        self.top_k = top_k
        self._chain = None
        self._vector_store: FAISS | None = None

    def index(self, docs: list[Document], index_path: str | None = None) -> None:
        if index_path:
            self._vector_store = load_or_build_vector_store(index_path, docs, embed_model=self.embed_model)
        else:
            self._vector_store = build_vector_store(docs, embed_model=self.embed_model)

        self._chain = build_rag_chain(vector_store=self._vector_store, top_k=self.top_k)
        print(f"Index ready ({len(docs)} source documents).")

    def ask(self, question: str) -> str:
        if self._chain is None:
            raise RuntimeError("Call .index() before .ask()")

        return self._chain.invoke({"user_question": question})
