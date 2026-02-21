import requests
import json
from typing import Dict
from .base import BaseLLM

class OllamaLLM(BaseLLM):
    def __init__(self, model: str = "llama3.1:8b", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url
        self._check_connection()
    
    def _check_connection(self):
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
        except Exception as e:
            raise ConnectionError(f"Ollama not running. Start with: ollama serve\nError: {e}")
    
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 2048) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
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