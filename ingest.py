from src.retriever.vector_store import ChromaRetriever
from pathlib import Path

def load_and_chunk_documents(directory: str, chunk_size: int = 500):
    chunks = []
    metadatas = []
    
    for file_path in Path(directory).rglob("*.txt"):
        text = file_path.read_text(encoding='utf-8')
        
        words = text.split()
        current_chunk = []
        current_length = 0
        
        for word in words:
            current_chunk.append(word)
            current_length += len(word) + 1
            
            if current_length >= chunk_size:
                chunks.append(" ".join(current_chunk))
                metadatas.append({
                    "source": str(file_path),
                    "filename": file_path.name
                })
                current_chunk = []
                current_length = 0
        
        if current_chunk:
            chunks.append(" ".join(current_chunk))
            metadatas.append({
                "source": str(file_path),
                "filename": file_path.name
            })
    
    return chunks, metadatas

if __name__ == "__main__":
    print("📚 Indexing documents...")
    chunks, metadatas = load_and_chunk_documents("./data/documents")
    print(f"Loaded {len(chunks)} chunks")
    
    retriever = ChromaRetriever()
    retriever.reset_collection()
    retriever.add_documents(chunks, metadatas)
    print("✅ Indexing complete!")