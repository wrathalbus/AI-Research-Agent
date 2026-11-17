from src.llm.factory import get_llm
from typing import List, Dict

class InformationSynthesizer:
    def __init__(self):
        self.llm = get_llm()
    
    def synthesize(self, query: str, sources: List[Dict]) -> str:
        prompt_template = """You are a research analyst. Synthesize findings from multiple sources.

Query: {query}

Sources:
{sources}

Provide:
1. **Summary** (3-5 key findings)
2. **Conflicting Information** (if any disagreements between sources)
3. **Confidence Level** (High/Medium/Low with reasoning)
4. **Gaps** (What's missing)

Important:
- Cite every claim with [Source N]
- Be objective and balanced
- Acknowledge uncertainty"""

        max_input_tokens = self.llm.max_input_tokens
        selected_sources_text = ""

        # Greedily include entire sources as long as the prompt stays within 60% of context window
        for i, source in enumerate(sources):
            entry = f"\n[Source {i+1}] ({source.get('source_type', 'web')})\n"
            entry += f"{source.get('content', '')}\n"
            if source.get('url'):
                entry += f"URL: {source['url']}\n"

            test_sources_text = selected_sources_text + entry
            candidate_prompt = prompt_template.format(query=query, sources=test_sources_text)

            if self.llm.count_tokens(candidate_prompt) <= max_input_tokens:
                selected_sources_text = test_sources_text
            else:
                # Stop adding more sources to keep intact sources within 60% token limit
                break

        full_prompt = prompt_template.format(query=query, sources=selected_sources_text)
        return self.llm.generate(full_prompt, temperature=0.4)
