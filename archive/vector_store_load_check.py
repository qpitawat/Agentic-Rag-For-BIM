import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

VECTOR_STORE_PATH = os.path.join(
    Path(__file__).parent.parent, "Data", "Chamchuri", "vector_store"
)

embedding = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-2",
    google_api_key=os.getenv("Gemini_key"),
)

vdb = FAISS.load_local(
    VECTOR_STORE_PATH, embedding, allow_dangerous_deserialization=True
)
index = vdb.index

print(index.ntotal, index.d, type(index).__name__)
