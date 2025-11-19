
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FAISS_INDEX_PATH = "vectorstore_index"
TOP_K = 4 

def retrieve_text_chunks(
    query: str,
    k: int = TOP_K,
    index_dir: str = FAISS_INDEX_PATH):
    # 1. Initialize embedding model
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # 2. Load persisted FAISS index
    db = FAISS.load_local(
        folder_path=index_dir,
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )

    # 3. Search for top‑k most similar documents
    results = db.similarity_search(query, k=k)

    # 4. Concatenate page_content from each Document
    return "\n\n".join(doc.page_content for doc in results)
