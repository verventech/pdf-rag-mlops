import os
import shutil
from fastapi import FastAPI, UploadFile, File, Query, HTTPException
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from groq import Groq

app = FastAPI(title="Verventech Backend Service")

# 1. Setup Vector DB
client = chromadb.PersistentClient(path="./verventech_db")
emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collection = client.get_or_create_collection(name="pdf_knowledge", embedding_function=emb_fn)

# 2. Setup LLM
GROQ_API_KEY = os.getenv("GROQ_API_KEY") # <--- Put your key here
groq_client = Groq(api_key=GROQ_API_KEY)

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

@app.post("/upload-pdf/")
async def upload(file: UploadFile = File(...)):
    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    reader = PdfReader(temp_path)
    text = "".join([p.extract_text() for p in reader.pages])
    chunks = splitter.split_text(text)
    
    collection.upsert(
        documents=chunks,
        ids=[f"{file.filename}_{i}" for i in range(len(chunks))],
        metadatas=[{"source": file.filename}] * len(chunks)
    )
    os.remove(temp_path)
    return {"status": "Success", "chunks": len(chunks)}

@app.get("/chat/")
async def chat(question: str):
    # Retrieve
    results = collection.query(query_texts=[question], n_results=3)
    context = "\n---\n".join(results['documents'][0])
    
    # Generate
    response = groq_client.chat.completions.create(
        messages=[
            {"role": "system", "content": "You are a Verventech Assistant. Use only the context provided."},
            {"role": "user", "content": f"Context: {context}\nQuestion: {question}"}
        ],
        model="llama-3.1-8b-instant",
        temperature=0.1
    )
    return {"answer": response.choices[0].message.content, "context": results['documents'][0]}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)