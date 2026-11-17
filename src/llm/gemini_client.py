from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
import json
from .base import BaseLLM
from typing import Dict, Optional

class GeminiLLM(BaseLLM):
    def __init__(self, api_key: str, model: str = "gemini-2.0-flash", context_window: int = 1048576):
        super().__init__(context_window=context_window)
        self.api_key = api_key
        self.model_name = model
        self.llm = ChatGoogleGenerativeAI(
            model=model,
            google_api_key=api_key,
            temperature=0.7
        )
    
    def count_tokens(self, text: str) -> int:
        try:
            return self.llm.get_num_tokens(text)
        except Exception:
            return max(1, len(text) // 4)
    
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: Optional[int] = None) -> str:
        # Configure model with per-call temperature and optional max_tokens
        kwargs = {"temperature": temperature}
        if max_tokens is not None:
            kwargs["max_output_tokens"] = max_tokens
            
        invocable_llm = self.llm.bind(**kwargs) if kwargs else self.llm
        response = invocable_llm.invoke([HumanMessage(content=prompt)])
        return response.content
    
    def generate_json(self, prompt: str) -> Dict:
        json_prompt = f"{prompt}\n\nRespond with valid JSON only."
        response = self.generate(json_prompt, temperature=0.3)
        response = response.replace('```json', '').replace('```', '').strip()
        return json.loads(response)

