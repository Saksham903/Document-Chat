from fastapi import FastAPI, UploadFile, File
import shutil
from rag import load_pdf, ask_question
from database import engine
from models import Base
from fastapi.middleware.cors import CORSMiddleware
Base.metadata.create_all(bind=engine)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"message": "AI Document Intelligence System Running"}


@app.post("/upload")
async def upload(file: UploadFile = File(...)):

    file_path = f"uploads/{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = load_pdf(file_path)

    return {"message": result}


@app.get("/ask")
def ask(query: str):

    answer = ask_question(query)

    return {"answer": answer}