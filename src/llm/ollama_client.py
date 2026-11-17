import requests
import json
from typing import Dict, Optional
from langsmith import traceable
from .base import BaseLLM

class OllamaLLM(BaseLLM):
    def __init__(self, model: str = "llama3.1:8b", base_url: str = "http://localhost:11434", context_window: int = 131072):
        super().__init__(context_window=context_window)
        self.model = model
        self.base_url = base_url
        self._check_connection()
    
    def _check_connection(self):
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
        except Exception as e:
            raise ConnectionError(f"Ollama not running. Start with: ollama serve\nError: {e}")
    
    def count_tokens(self, text: str) -> int:
        try:
            response = requests.post(
                f"{self.base_url}/api/tokenize",
                json={"model": self.model, "prompt": text}
            )
            response.raise_for_status()
            tokens = response.json().get("tokens", [])
            return len(tokens)
        except Exception:
            # Fallback estimation if tokenization API is unavailable
            return max(1, len(text) // 4)

    @traceable(run_type="llm", name="ollama_generate")
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: Optional[int] = None) -> str:
        options = {
            "temperature": temperature,
            "num_ctx": self.context_window
        }
        if max_tokens is not None:
            options["num_predict"] = max_tokens
            
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": options
        }
        
        response = requests.post(f"{self.base_url}/api/generate", json=payload)
        response.raise_for_status()
        return response.json()["response"]

    
    def generate_json(self, prompt: str) -> Dict:
        json_prompt = f"""{prompt}

        You must respond with valid JSON only. No explanations or markdown.
        Start your response with {{ and end with }}
        """
                
        response = self.generate(json_prompt, temperature=0.3)
        
        try:
            start = response.find('{')
            end = response.rfind('}') + 1
            json_str = response[start:end]
            return json.loads(json_str)
        except Exception as e:
            raise ValueError(f"Failed to parse JSON: {e}\nResponse: {response}")
