from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Literal
from app.rag.retriever import KryRetriever
from app.rag.translator import Translator

router = APIRouter()

# Initialize retriever once (or dependency inject it if preferred)
try:
    retriever = KryRetriever()
except Exception as e:
    print(f"Failed to initialize retriever: {e}")
    retriever = None

# Initialize translator
try:
    translator = Translator()
except Exception as e:
    print(f"Failed to initialize translator: {e}")
    translator = None

class Message(BaseModel):
    role: str
    content: str

class QueryRequest(BaseModel):
    query: str
    history: List[Message] = []
    language: Literal["en", "sv"] = Field(default="sv", description="Language code: 'en' for English, 'sv' for Swedish")

class QueryResponse(BaseModel):
    answer: str

@router.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    if not retriever:
        raise HTTPException(status_code=503, detail="Retriever not initialized. Service unavailable.")
    
    if not translator:
        raise HTTPException(status_code=503, detail="Translator not initialized. Service unavailable.")
    
    try:
        # Get answer in Swedish from retriever (line 32)
        answer_swedish = retriever.query(request.query, request.history)
        
        print(f"Answer in Swedish: {answer_swedish}")
        print(f"Request language: {request.language}")
        
        # Translate to target language if not Swedish
        answer = translator.translate(answer_swedish, request.language)
        
        return QueryResponse(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
