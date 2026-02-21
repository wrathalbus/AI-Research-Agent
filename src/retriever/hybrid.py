from .vector_store import ChromaRetriever
from .web_search import WebSearcher
from typing import List, Dict

class HybridRetriever:
    def __init__(self):
        self.vector_store = ChromaRetriever()
        self.web_search = WebSearcher()
    
    def retrieve(self, query: str, use_web: bool = True) -> List[Dict]:
        all_results = []
        
        # Vector search
        vector_results = self.vector_store.search(query, top_k=5)
        all_results.extend(vector_results)
        
        # Web search
        if use_web:
            web_results = self.web_search.search(query, max_results=3)
            all_results.extend(web_results)
        
        # Deduplicate
        unique_results = self._deduplicate(all_results)
        
        # Sort by score
        return sorted(unique_results, key=lambda x: x['score'], reverse=True)[:8]
    
    def _deduplicate(self, results: List[Dict]) -> List[Dict]:
        unique = []
        seen_content = set()
        
        for result in results:
            content_hash = hash(result['content'][:100])
            if content_hash not in seen_content:
                unique.append(result)
                seen_content.add(content_hash)
        
        return unique