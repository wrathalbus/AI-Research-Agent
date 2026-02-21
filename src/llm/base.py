from abc import ABC, abstractmethod
from typing import Dict

class BaseLLM(ABC):
    @abstractmethod
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: int = 2048) -> str:
        """Generate text completion"""
        pass
    
    @abstractmethod
    def generate_json(self, prompt: str) -> Dict:
        """Generate and parse JSON output"""
        pass