from langchain_community.vectorstores import FAISS, Chroma
from embedder import get_embeddings

def create_vectorstore(chunks, backend="faiss"):
    embeddings = get_embeddings()
    if backend == "faiss":
        return FAISS.from_texts(chunks, embeddings)
    elif backend == "chroma":
        return Chroma.from_texts(chunks, embeddings)
    else:
        raise ValueError("Unsupported vector store backend")
