# AI Research Agent

Set up `.env` with:

```env
# LangSmith Observability
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=Research-agent

# Provider selection: 'gemini' or 'ollama'
LLM_PROVIDER=gemini

# Gemini Configuration
GOOGLE_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-2.0-flash
GEMINI_CONTEXT_WINDOW=1048576

# Ollama Configuration
OLLAMA_MODEL=llama3.1:8b
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_CONTEXT_WINDOW=131072
```

## Running the App

### 1. Streamlit Web UI
```bash
streamlit run app.py
```

### 2. CLI Mode
```bash
python -m src.main
```

