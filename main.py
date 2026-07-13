import json
import os
from contextlib import asynccontextmanager

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from persona import create_persona_documents
from persona_store import already_indexed, build_connection_string, ensure_schema, get_connection
from rag import PersonaRAG
from schemas import ChatRequest, ChatResponse, HealthResponse

load_dotenv()

PARQUET_PATH = os.getenv("PARQUET_PATH", "hf://datasets/nvidia/Nemotron-Personas-Vietnam/data/train-00000-of-00001.parquet")
TOP_K = int(os.getenv("TOP_K", "3"))
DOC_LIMIT = os.getenv("DOC_LIMIT")

rag = PersonaRAG(top_k=TOP_K)
_doc_count = 0
_conn = None


def _connection_string_from_env() -> str:
    creds = json.loads(os.environ["DB_CREDENTIALS_JSON"])
    return build_connection_string(
        host=creds["host"],
        port=creds["port"],
        dbname=creds["dbname"],
        user=creds["username"],
        password=creds["password"],
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _doc_count, _conn

    _conn = get_connection(_connection_string_from_env())
    ensure_schema(_conn)

    if already_indexed(_conn):
        _doc_count = rag.index(_conn)
    else:
        df = pd.read_parquet(PARQUET_PATH)
        if DOC_LIMIT:
            df = df.iloc[:int(DOC_LIMIT)]
        raw_docs = create_persona_documents(df)
        _doc_count = rag.index(_conn, docs=raw_docs)

    yield
    _conn.close()


app = FastAPI(title="Persona RAG Chatbot", lifespan=lifespan)


@app.get("/health-check-status", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", documents_indexed=_doc_count)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        answer = rag.ask(question=request.question)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return ChatResponse(answer=answer)