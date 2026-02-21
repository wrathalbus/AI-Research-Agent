from src.llm.factory import get_llm
from typing import List, Dict

class InformationSynthesizer:
    def __init__(self):
        self.llm = get_llm()
    
    def synthesize(self, query: str, sources: List[Dict]) -> str:
        source_text = ""
        for i, source in enumerate(sources):
            source_text += f"\n[Source {i+1}] ({source['source_type']})\n"
            source_text += f"{source['content']}\n"
            if source.get('url'):
                source_text += f"URL: {source['url']}\n"
        
        prompt = f"""You are a research analyst. Synthesize findings from multiple sources.

            Query: {query}

            Sources:
            {source_text}

            Provide:
            1. **Summary** (3-5 key findings)
            2. **Conflicting Information** (if any disagreements between sources)
            3. **Confidence Level** (High/Medium/Low with reasoning)
            4. **Gaps** (What's missing)

            Important:
            - Cite every claim with [Source N]
            - Be objective and balanced
            - Acknowledge uncertainty"""
        
        return self.llm.generate(prompt, temperature=0.4, max_tokens=1500)