# MedGuide AI

An educational medical chatbot that costs nothing to run. The open-source AI models run on your own computer. It searches a medical book, searches the web when the book is not enough, describes images, and answers with sources. It is **not** a doctor and does not diagnose.

| Part | Technology |
|---|---|
| Chat model | Qwen 2.5 1.5B through [Ollama](https://ollama.com) |
| Image model | Moondream through Ollama |
| Embeddings | `all-minilm` through Ollama (384 dimensions) |
| Vector database | Pinecone (free tier), with a local SQLite copy as backup |
| Workflow | LangGraph: retrieve → route → web search (if needed) → answer |
| Web search | Tavily (optional, free tier) |
| Voice | The browser's built-in speech features |
| Backend and UI | FastAPI, plain HTML, CSS and JavaScript |

## Quick start (Windows)

1. Install Python 3.12 and [Ollama](https://ollama.com/download), then download the models:
   ```powershell
   ollama pull qwen2.5:1.5b-instruct
   ollama pull all-minilm
   ollama pull moondream
   ```
2. In the project folder, install the libraries:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and add your free [Pinecone](https://app.pinecone.io) key.
4. Put the book at `data/Medical_book.pdf`. It is copyrighted, so it is not in this repository.
5. Load the book (one time only):
   ```powershell
   .\.venv\Scripts\python.exe ingest.py
   ```
6. Start the app and open http://127.0.0.1:8000
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
   ```

See [SETUP.md](SETUP.md) for settings, macOS / Linux commands and troubleshooting.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover tests
```

## Limitations

This is a class project, not a medical device. The small model can make mistakes, so check its answers against the sources. The book is from 2002 and covers topics A to B only. The image model cannot confirm or rule out a disease. Do not enter real patient information: web searches are sent to Tavily, question vectors are sent to Pinecone, and voice input may be processed by your browser's vendor.

The picture in `docs/` shows the first design. In this version, Ollama replaces OpenAI and the browser handles voice.
