from ddgs import DDGS
from typing import List, Dict
from langsmith import traceable

class WebSearcher:
    def __init__(self):
        self.ddg = DDGS()
    
    @traceable(run_type="retriever", name="duckduckgo_search")
    def search(self, query: str, max_results: int = 3) -> List[Dict]:
        try:
            results = list(self.ddg.text(query, max_results=max_results))

            for i, res in enumerate(results):
                print(f"{i+1}. {res.get('title', '')} - {res.get('href', '')} - content: len- {len(res.get('body', ''))} - {res.get('body', '')[:100]}")
                print("-" * 50)

            return [
                {
                    "content": result.get("body", ""),
                    "url": result.get("href", ""),
                    "title": result.get("title", ""),
                    "score": 0.8,
                    "source_type": "web",
                    "metadata": {"title": result.get("title", "")}
                }
                for result in results
            ]
        except Exception as e:
            print(f"Web search error: {e}")
            return []
    
    def search_news(self, query: str, max_results: int = 3) -> List[Dict]:
        try:
            results = list(self.ddg.news(query, max_results=max_results))
            
            return [
                {
                    "content": result.get("body", ""),
                    "url": result.get("url", ""),
                    "title": result.get("title", ""),
                    "date": result.get("date", ""),
                    "score": 0.8,
                    "source_type": "news",
                    "metadata": {
                        "title": result.get("title", ""),
                        "date": result.get("date", "")
                    }
                }
                for result in results
            ]
        except Exception as e:
            print(f"News search error: {e}")
            return []