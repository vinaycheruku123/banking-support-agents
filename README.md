# Banking Customer Support AI Agent

A multi-agent assistant that classifies banking customer messages, replies to feedback, opens support tickets and reports ticket status. Built with LangGraph, SQLite and Streamlit.

## Run it

```
pip install -r requirements.txt
export OPENAI_API_KEY="your-key"      # Windows PowerShell: $env:OPENAI_API_KEY="your-key"
streamlit run app.py
```

The default model is `gpt-6-luna`. Set `LLM_MODEL` to change it.

Without an API key the app still runs, using keyword rules and default sentences. The sidebar shows a warning in that mode.

### Use a local model instead

Any OpenAI-compatible server works. The saved results used Qwen2.5-3B-Instruct (Q4_K_M GGUF) on llama.cpp:

```
export OPENAI_API_KEY=local
export OPENAI_BASE_URL=http://127.0.0.1:8001/v1
export LLM_MODEL=qwen2.5-3b-instruct
export LLM_TEMPERATURE=0
```

## Files

| File | Purpose |
|---|---|
| `Banking_Support_Multi_Agent.ipynb` | Full walkthrough with saved outputs |
| `llm.py` | Language model access |
| `database.py` | Tickets, logs and corrections (SQLite) |
| `agents.py` | Classifier, Feedback Handler and Query Handler |
| `workflow.py` | LangGraph routing and logging |
| `evaluation.py` | Test cases, QA checks and LLM judge |
| `app.py` | Streamlit dashboard |
