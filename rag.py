from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from langchain_google_genai import ChatGoogleGenerativeAI

from persona_store import already_indexed, ensure_schema, get_indexed_count, index_documents, similarity_search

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


def build_rag_chain(conn, top_k: int = 3):
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", max_tokens=2048)

    rewrite_chain = REWRITE_PROMPT | llm | StrOutputParser()
    answer_chain = ANSWER_PROMPT | llm | StrOutputParser()

    def retrieve_and_answer(inputs: dict) -> str:
        user_question = inputs["user_question"]

        rewritten_question = rewrite_chain.invoke({"user_question": user_question})

        retrieved_chunks = similarity_search(conn, rewritten_question, k=top_k)
        retrieved_content = "\n\n".join(retrieved_chunks)

        answer = answer_chain.invoke({
            "context": retrieved_content,
            "user_question": user_question,
        })

        return answer

    return RunnableLambda(retrieve_and_answer)


class PersonaRAG:
    def __init__(self, top_k: int = 3):
        self.top_k = top_k
        self._chain = None

    def index(self, conn, docs: list[Document] | None = None) -> int:
        """Ensures the pgvector schema exists, indexes docs if the table is
        empty, and builds the retrieval chain. Returns the current row count."""
        ensure_schema(conn)

        if already_indexed(conn):
            print("persona_embeddings already populated - skipping re-index.")
        elif docs:
            inserted = index_documents(conn, docs)
            print(f"Indexed {inserted} chunks into pgvector.")
        else:
            raise ValueError("No existing index found in RDS, and no documents were provided to build one.")

        self._chain = build_rag_chain(conn, top_k=self.top_k)
        return get_indexed_count(conn)

    def ask(self, question: str) -> str:
        if self._chain is None:
            raise RuntimeError("Call .index() before .ask()")
        return self._chain.invoke({"user_question": question})