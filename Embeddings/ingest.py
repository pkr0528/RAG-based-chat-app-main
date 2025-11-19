# ingest.py
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from sentence_transformers import SentenceTransformer
from langchain.embeddings import HuggingFaceEmbeddings
import os
# === CONFIG ===
PDF_PATH = "data\Major_project_report(b6)updated.pdf"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
FAISS_INDEX_PATH = "vectorstore_index"

# === Load PDF ===
def load_pdf(path):
    print(f"Loading PDF: {path}")
    loader = PyMuPDFLoader(path)
    return loader.load()

# === Split Document ===
def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(docs)

# === Generate Embeddings ===
def create_embeddings_model(model_name):
    return HuggingFaceEmbeddings(model_name=model_name)

# === Create or Load FAISS VectorStore ===
def build_vectorstore(docs, embeddings, save_path=None):
    print("Creating FAISS vector index...")
    vectorstore = FAISS.from_documents(docs, embeddings)
    if save_path:
        vectorstore.save_local(save_path)
        print(f"FAISS index saved to: {save_path}")
    return vectorstore

if __name__ == "__main__":
    # Step 1: Load and preprocess
    raw_docs = load_pdf(PDF_PATH)
    docs = split_docs(raw_docs)

    # Step 2: Embeddings
    embeddings = create_embeddings_model(EMBEDDING_MODEL_NAME)

    # Step 3: Build and save vector index
    build_vectorstore(docs, embeddings, save_path=FAISS_INDEX_PATH)
