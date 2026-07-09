import time

import psycopg2
from pgvector.psycopg2 import register_vector

from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBEDDING_DIM = 768


class _GeminiEmbeddings(GoogleGenerativeAIEmbeddings):
    def embed_query(self, text: str) -> list[float]:
        config = self._build_config(
            task_type=self.task_type or "RETRIEVAL_QUERY",
            title=None,
            output_dimensionality=self.output_dimensionality,
        )
        result = self.client.models.embed_content(
            model=self.model,
            contents=[{"parts": [{"text": text}]}],
            config=config,
        )
        return list(result.embeddings[0].values)


def build_connection_string(host: str, port: str, dbname: str, user: str, password: str) -> str:
    return f"host={host} port={port} dbname={dbname} user={user} password={password}"


def get_connection(conn_string: str):
    return psycopg2.connect(conn_string)


def ensure_schema(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS persona_embeddings (
                id BIGSERIAL PRIMARY KEY,
                persona_id TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding VECTOR({EMBEDDING_DIM}) NOT NULL
            );
        """)

        cur.execute("""
            CREATE INDEX IF NOT EXISTS persona_embeddings_hnsw_idx
            ON persona_embeddings USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64);
        """)
    conn.commit()

    register_vector(conn)


def already_indexed(conn) -> bool:
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM persona_embeddings;")
        (count,) = cur.fetchone()
    return count > 0


def get_indexed_count(conn) -> int:
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM persona_embeddings;")
        (count,) = cur.fetchone()
    return count


def index_documents(
    conn,
    raw_docs: list[Document],
    embed_model: str = "gemini-embedding-001",
    chunk_size: int = 1000,
    chunk_overlap: int = 125,
    batch_size: int = 80,
    retry_sleep_seconds: int = 60,
) -> int:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)

    embeddings = _GeminiEmbeddings(
        model=embed_model,
        task_type="RETRIEVAL_DOCUMENT",
        output_dimensionality=EMBEDDING_DIM,
    )

    inserted = 0
    with conn.cursor() as cur:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            texts = [c.page_content for c in batch]

            while True:
                try:
                    vectors = embeddings.embed_documents(texts)
                    break
                except Exception as e:
                    if "RESOURCE_EXHAUSTED" in str(e):
                        print(f"Quota hit at batch {i // batch_size}. Sleeping {retry_sleep_seconds}s...")
                        time.sleep(retry_sleep_seconds)
                    else:
                        raise

            for chunk, vector in zip(batch, vectors):
                cur.execute(
                    "INSERT INTO persona_embeddings (persona_id, content, embedding) VALUES (%s, %s, %s);",
                    (chunk.metadata.get("persona_id"), chunk.page_content, vector),
                )
                inserted += 1

            conn.commit()
            print(f"Indexed {inserted}/{len(chunks)} chunks...")

    return inserted


def similarity_search(conn, query: str, k: int = 3, embed_model: str = "gemini-embedding-001") -> list[str]:
    query_embeddings = _GeminiEmbeddings(
        model=embed_model,
        task_type="RETRIEVAL_QUERY",
        output_dimensionality=EMBEDDING_DIM,
    )
    query_vector = query_embeddings.embed_query(query)

    with conn.cursor() as cur:
        cur.execute(
            "SELECT content FROM persona_embeddings ORDER BY embedding <=> %s::vector LIMIT %s;",
            (query_vector, k),
        )
        rows = cur.fetchall()

    return [row[0] for row in rows]