from abc import ABC, abstractmethod
from typing import Dict, Optional

class BaseLLM(ABC):
    def __init__(self, context_window: int = 128000):
        self.context_window = context_window

    @property
    def max_input_tokens(self) -> int:
        """60% of the total context window reserved for inputs"""
        return int(self.context_window * 0.6)

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count tokens for the given text"""
        pass

    @abstractmethod
    def generate(self, prompt: str, temperature: float = 0.7, max_tokens: Optional[int] = None) -> str:
        """Generate text completion without hard output truncation if max_tokens is None"""
        pass
    
    @abstractmethod
    def generate_json(self, prompt: str) -> Dict:
        """Generate and parse JSON output"""
        pass
