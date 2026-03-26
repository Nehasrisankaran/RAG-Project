# 📚 Academic Research Assistant

A complete context-aware Retrieval-Augmented Generation (RAG) pipeline designed for chatting with academic papers, documentation, and data files. 

Powered by **Groq** (`llama-3.3-70b-versatile`), **FastAPI**, **Streamlit**, and **LangChain**.

## Features

- **Multi-Format Support**: Automatically parses and indexes `.pdf`, `.docx`, and `.xlsx` files.
- **Dynamic Personas**: Chat with your data using specialized system prompts:
  - 🎓 *Junior Researcher*: Simple explanations with exact source citations.
  - 🔬 *Senior Scientist*: Concise, highly technical briefings.
  - 📋 *Internal Reviewer*: Direct answers followed by a critical assessment of the retrieval quality.
- **Smart Query Optimization**: Uses an LLM to rewrite and expand conversational user queries into dense, keyword-rich search queries before hitting the vector database.
- **Live Re-indexing**: Upload new documents directly through the UI to instantly rebuild the FAISS vector store without restarting the server.

---

## 📁 Project Structure

```text
.
├── main.py              # FastAPI back-end server (RAG pipeline)
├── app.py               # Streamlit front-end chat interface
├── requirements.txt     # Python dependencies
└── data/                # Directory for your documents (PDF, DOCX, XLSX)
```

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have Python 3.10+ installed.

### 2. Install Dependencies
Install all required packages from `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 3. Add Your Documents
Drop any `.pdf`, `.docx`, or `.xlsx` files into the `data/` folder. The system will automatically index them on startup.

### 4. Setup API Key
Get an API key from [Groq](https://console.groq.com/keys) and set it as an environment variable:
- **Windows (PowerShell):** `$env:GROQ_API_KEY="your_api_key"`
- **macOS/Linux:** `export GROQ_API_KEY="your_api_key"`

---

## 🏃 Running the Application

You need two terminal windows to run both the backend and frontend simultaneously.

### Terminal 1: Start the Backend (FastAPI)
```bash
uvicorn main:app --port 8000 --reload
```
*The backend will parse your files, build embeddings using sentence-transformers, and expose endpoints on `http://127.0.0.1:8000`.*

### Terminal 2: Start the Frontend (Streamlit)
```bash
streamlit run app.py
```
*The UI will launch in your browser at `http://localhost:8501`.*

---

## 🔌 API Endpoints (Backend)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/` | Health check and system status. |
| `POST` | `/ask` | Submit a query and a persona. Returns an AI response with source citations. |
| `POST` | `/upload` | Upload a new `.pdf`, `.docx`, or `.xlsx` file to the `data/` directory. |
| `POST` | `/reindex` | Force a rebuild of the FAISS vector store to include newly uploaded files. |
