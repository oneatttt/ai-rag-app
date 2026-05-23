from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from langchain_ollama import ChatOllama
from fastapi.responses import StreamingResponse

from pypdf import PdfReader
import os

from app.services.rag_service import save_to_qdrant
from app.services.rag_service import rag_chat
from app.services.rag_service import rag_chat_stream
from app.services.rag_service import rag_chat_memory
app = FastAPI()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

llm = ChatOllama(
    model="qwen3"
)

class ChatRequest(BaseModel):
    query: str
    session_id: str = "default"

@app.get("/")
def home():
    return {"message": "hi,AI RAG Project Running"}

@app.post("/chat")
def chat(req: ChatRequest):

    answer = rag_chat_memory(
        req.query,
        req.session_id
    )

    return {
        "answer": answer
    }

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)

    reader = PdfReader(file_path)
    text = ""

    for page in reader.pages:
        text += page.extract_text() or ""  # 修复：防止None报错

    save_to_qdrant(text)

    return {
        "filename": file.filename,
        "content_preview": text[:500]
    }

@app.post("/chat_stream")
async def chat_stream(req: ChatRequest):

    return StreamingResponse(
        rag_chat_stream(req.query),
        media_type="text/plain"
    )

