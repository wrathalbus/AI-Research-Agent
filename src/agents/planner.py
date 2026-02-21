from src.llm.factory import get_llm
from typing import List, Dict
import json

class ResearchPlanner:
    def __init__(self):
        self.llm = get_llm()
    
    def plan(self, query: str, memory_context: List[str] = None) -> List[Dict]:
        context = "\n".join(memory_context or ["No previous context"])
        
        prompt = f"""You are a research planning expert. Break down this query into 2-4 sub-questions.

            User Query: {query}
            Previous Context: {context}
            
            Create sub-questions that:
            1. Cover different aspects
            2. Enable multi-hop reasoning
            3. Have clear priorities (1=critical, 2=important, 3=optional)

            Output as JSON:
            {{
            "sub_questions": [
                {{"question": "What is X?", "priority": 1, "dependencies": []}},
                {{"question": "How does X relate to Y?", "priority": 2, "dependencies": [0]}}
            ]
            }}"""
        
        try:
            result = self.llm.generate_json(prompt)
            return result.get("sub_questions", [])
        except Exception as e:
            print(f"Planning error: {e}")
            return [{"question": query, "priority": 1, "dependencies": []}]