import google.generativeai as genai
import json
from .base import BaseLLM
from typing import Dict

class GeminiLLM(BaseLLM):
    def __init__(self, api_key: str, model: str = "gemini-2.0-flash"):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model)
    
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 2048) -> str:
        response = self.model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                temperature=temperature,
                max_output_tokens=max_tokens
            )
        )
        return response.text
    
    def generate_json(self, prompt: str) -> Dict:
        json_prompt = f"{prompt}\n\nRespond with valid JSON only."
        response = self.generate(json_prompt, temperature=0.3)
        response = response.replace('```json', '').replace('```', '').strip()
        return json.loads(response)