import chromadb
from chromadb.config import Settings
from langchain_ollama import OllamaEmbeddings
from typing import List, Dict
import os

class ChromaRetriever:
    def __init__(self, persist_directory: str = "./data/chroma_db"):
        self.client = chromadb.Client(Settings(
            persist_directory=persist_directory,
            anonymized_telemetry=False
        ))
        
        embedding_model = os.getenv("EMBEDDING_MODEL", "snowflake-arctic-embed:22m")
        self.embedder = OllamaEmbeddings(model=embedding_model)
        
        self.collection = self.client.get_or_create_collection(
            name="research_docs",
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_documents(self, texts: List[str], metadatas: List[Dict] = None):

        embeddings = self.embedder.embed_documents(texts)

        ids = [f"doc_{i}" for i in range(len(texts))]
        
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas or [{} for _ in texts],
            ids=ids
        )
        print(f"Added {len(texts)} documents to ChromaDB")
    
    def search(self, query: str, top_k: int = 5, filter_dict: Dict = None) -> List[Dict]:
        query_embedding = self.embedder.embed_query(query)
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_dict
        )
        
        documents = []
        for i in range(len(results['ids'][0])):
            documents.append({
                "content": results['documents'][0][i],
                "metadata": results['metadatas'][0][i],
                "score": 1 - results['distances'][0][i],
                "source_type": "vector"
            })
        
        return documents
    
    def reset_collection(self):
        self.client.delete_collection("research_docs")
        self.collection = self.client.create_collection("research_docs")