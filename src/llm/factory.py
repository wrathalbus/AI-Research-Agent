import os
from .ollama_client import OllamaLLM
from .gemini_client import GeminiLLM
from .base import BaseLLM

def get_llm() -> BaseLLM:
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    
    if provider == "ollama":
        model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        context_window = int(os.getenv("OLLAMA_CONTEXT_WINDOW", "131072"))
        return OllamaLLM(
            model=model,
            base_url=base_url,
            context_window=context_window
        )
    elif provider == "gemini":
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not set in .env")
        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        context_window = int(os.getenv("GEMINI_CONTEXT_WINDOW", "1048576"))
        return GeminiLLM(
            api_key=api_key,
            model=model,
            context_window=context_window
        )
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")
