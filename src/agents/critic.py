from src.llm.factory import get_llm
from typing import List, Dict
import re

class FactCritic:
    def __init__(self):
        self.llm = get_llm()
    
    def verify_synthesis(self, synthesis: str, sources: List[Dict]) -> Dict:
        prompt_template = """You are a fact-checker. Verify this research summary against source documents.

Summary to verify:
{synthesis}

Source Documents:
{sources}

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
        max_input_tokens = self.llm.max_input_tokens
        selected_sources = []

        # Fit complete sources up to 60% token limit
        for i, s in enumerate(sources):
            entry = f"Source {i+1}: {s.get('content', '')}"
            test_sources_text = "\n\n".join(selected_sources + [entry])
            candidate_prompt = prompt_template.format(synthesis=synthesis, sources=test_sources_text)

            if self.llm.count_tokens(candidate_prompt) <= max_input_tokens:
                selected_sources.append(entry)
            else:
                break

        full_prompt = prompt_template.format(synthesis=synthesis, sources="\n\n".join(selected_sources))
        
        try:
            return self.llm.generate_json(full_prompt)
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
