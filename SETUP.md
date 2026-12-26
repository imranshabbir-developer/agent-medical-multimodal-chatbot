# MedGuide AI: Setup Guide

No paid API is needed. The [README](README.md) has the quick start; this file has the details.

## Requirements

- Python 3.11 or 3.12
- Ollama, running in the background
- About 8 GB of RAM and 6 GB of free disk space
- Chrome or Edge for voice input

## macOS / Linux commands

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python ingest.py
.venv/bin/python -m uvicorn app.main:app --port 8000
```

## Settings (all optional)

Copy `.env.example` to `.env` to change anything. Restart the app afterwards. Never share your `.env` file.

| Variable | Meaning |
|---|---|
| `TAVILY_API_KEY` | Turns on web search. Free key from https://app.tavily.com |
| `CHAT_MODEL` | `qwen2.5:3b-instruct` gives better answers but is slower |
| `VISION_MODEL` | Model that describes images |
| `EMBED_MODEL` | Search model. If you change it, delete `medical_kb.db` and run `ingest.py` again |
| `OLLAMA_URL` | Address of the Ollama server |
| `API_TOKEN` | Optional password. Enter the same value under "API access" on the page |
| `ALLOWED_ORIGINS` | Websites allowed to call the API |

## How it works

1. The browser sends the question to `/api/chat`. An image is described first by the image model.
2. **Retrieve:** the question becomes a vector, and the closest book passages are found.
3. **Route:** if the best match is weak, or the question asks for something current, the agent also searches the web.
4. **Answer:** the chat model writes the answer from the passages and web results.

| File | Purpose |
|---|---|
| `app/main.py` | API endpoints and web page |
| `app/agent.py` | LangGraph workflow, system prompt, emergency check |
| `app/knowledge.py` | Local vector search |
| `app/llm.py` | Connection to Ollama |
| `app/config.py` | Settings |
| `ingest.py` | Loads the PDF. Safe to stop and run again |
| `templates/`, `static/` | User interface |
| `medical_kb.db` | Search index (created by `ingest.py`) |
| `medical_memory.db` | Saved conversations |

## Common problems

| Problem | Fix |
|---|---|
| "Start Ollama" | Open the Ollama app |
| "Run: ollama pull ..." | Run that command in a terminal |
| "Run: python ingest.py" | Load the book (README, step 4) |
| Slow answers | Close other programs, especially browser tabs. The first answer is the slowest |
| Port 8000 is in use | Add `--port 8001`, and open that port in the browser |
| Voice input does not work | Use Chrome or Edge, allow the microphone, and check the internet connection |
