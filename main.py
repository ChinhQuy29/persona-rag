import os
from contextlib import asynccontextmanager

import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from persona import create_persona_documents
from rag import PersonaRAG
from schemas import ChatRequest, ChatResponse, HealthResponse

load_dotenv()

PARQUET_PATH = os.getenv("PARQUET_PATH", "hf://datasets/nvidia/Nemotron-Personas-Vietnam/data/train-00000-of-00001.parquet")
INDEX_PATH = os.getenv("INDEX_PATH", "data/faiss_index")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
TOP_K = int(os.getenv("TOP_K", "3"))
DOC_LIMIT = os.getenv("DOC_LIMIT")

rag = PersonaRAG(embed_model=EMBED_MODEL, top_k=TOP_K)
_doc_count = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _doc_count

    df = pd.read_parquet(PARQUET_PATH)
    if DOC_LIMIT:
        df = df.iloc[:int(DOC_LIMIT)]

    raw_docs = create_persona_documents(df)
    _doc_count = len(raw_docs)

    rag.index(raw_docs, index_path=INDEX_PATH)

    yield

app = FastAPI(title="Persona RAG Chatbot", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", documents_indexed=_doc_count)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        answer = rag.ask(question=request.question)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    return ChatResponse(answer=answer)
