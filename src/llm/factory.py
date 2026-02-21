import os
from .ollama_client import OllamaLLM
from .gemini_client import GeminiLLM
from .base import BaseLLM

def get_llm() -> BaseLLM:
    provider = os.getenv("LLM_PROVIDER", "ollama")
    
    if provider == "ollama":
        return OllamaLLM(
            model=os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        )
    elif provider == "gemini":
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not set in .env")
        return GeminiLLM(api_key=api_key)
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")