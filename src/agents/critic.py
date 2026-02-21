from src.llm.factory import get_llm
from typing import List, Dict
import re

class FactCritic:
    def __init__(self):
        self.llm = get_llm()
    
    def verify_synthesis(self, synthesis: str, sources: List[Dict]) -> Dict:
        source_text = "\n\n".join([
            f"Source {i+1}: {s['content']}" 
            for i, s in enumerate(sources)
        ])
        
        prompt = f"""You are a fact-checker. Verify this research summary against source documents.

            Summary to verify:
            {synthesis}

            Source Documents:
            {source_text}

            For each major claim in the summary:
            1. Find supporting/contradicting evidence
            2. Rate confidence: HIGH (directly stated) / MEDIUM (implied) / LOW (not found)

            Output as JSON:
            {{
            "verified_claims": ["claim 1", "claim 2"],
            "unverified_claims": ["claim 3"],
            "contradictions": ["claim 4 contradicts Source 2"],
            "overall_confidence": "MEDIUM"
            }}
            """
        
        try:
            return self.llm.generate_json(prompt)
        except Exception as e:
            print(f"Fact-check error: {e}")
            return {
                "verified_claims": [],
                "unverified_claims": [],
                "contradictions": [],
                "overall_confidence": "UNKNOWN"
            }
    
    def extract_claims(self, text: str) -> List[str]:
        sentences = re.split(r'[.!?]+', text)
        claims = [s.strip() for s in sentences if len(s.strip()) > 20]
        return claims[:10]