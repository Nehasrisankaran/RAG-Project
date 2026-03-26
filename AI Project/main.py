"""
Academic Research Assistant — Context-Aware RAG Pipeline
========================================================
A single FastAPI application that:
  1. Indexes PDF, DOCX, and XLSX documents from ./data into a FAISS vector store.
  2. Rewrites vague user queries into search-optimized queries using an LLM.
  3. Retrieves the most relevant document chunks via semantic search.
  4. Synthesizes answers using a dynamic persona system prompt.

Run:
    uvicorn main:app --reload --port 8000
"""

# ──────────────────────────────────────────────────────────────────────────────
# Imports
# ──────────────────────────────────────────────────────────────────────────────
import os
import glob
import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# LangChain — document loading & splitting
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import UnstructuredWordDocumentLoader
from langchain_community.document_loaders import UnstructuredExcelLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# LangChain — embeddings & vector store
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# LangChain — LLM (Groq)
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

# Directory that holds the document corpus
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# Chunking parameters
CHUNK_SIZE = 1_000          # characters per chunk
CHUNK_OVERLAP = 200         # overlap between consecutive chunks

# Embedding model (runs locally — no API key needed)
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Number of chunks to retrieve per query
TOP_K = 5

# Groq API key — set via environment variable before running:
#   $env:GROQ_API_KEY = "your-key-here"   (PowerShell)
#   export GROQ_API_KEY="your-key-here"   (bash)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# Supported file extensions and their loaders
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".xlsx"}


# ──────────────────────────────────────────────────────────────────────────────
# Global state — populated at startup
# ──────────────────────────────────────────────────────────────────────────────
vector_store: FAISS | None = None       # FAISS index
llm: ChatGroq | None = None            # Groq LLM instance
embeddings: HuggingFaceEmbeddings | None = None  # cached embeddings model


# ──────────────────────────────────────────────────────────────────────────────
# Helper — load a single file based on its extension
# ──────────────────────────────────────────────────────────────────────────────
def load_single_file(file_path: str):
    """Route a file to the appropriate LangChain document loader."""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".docx":
        loader = UnstructuredWordDocumentLoader(file_path)
    elif ext == ".xlsx":
        loader = UnstructuredExcelLoader(file_path)
    else:
        logger.warning("Skipping unsupported file type: %s", file_path)
        return []

    docs = loader.load()
    logger.info("  ➜ Loaded %d page(s)/element(s) from %s", len(docs), os.path.basename(file_path))
    return docs


# ──────────────────────────────────────────────────────────────────────────────
# 1. DATA INDEXING PIPELINE
# ──────────────────────────────────────────────────────────────────────────────
def build_vector_store() -> FAISS:
    """
    Load every PDF, DOCX, and XLSX in DATA_DIR ➜ split into chunks ➜ embed
    with HuggingFace sentence-transformers ➜ store in FAISS.
    """
    global embeddings

    # Ensure the data directory exists
    os.makedirs(DATA_DIR, exist_ok=True)

    # --- Discover all supported files ---
    all_files = []
    for ext in SUPPORTED_EXTENSIONS:
        pattern = os.path.join(DATA_DIR, f"*{ext}")
        all_files.extend(glob.glob(pattern))

    if not all_files:
        raise FileNotFoundError(
            f"No supported files (.pdf, .docx, .xlsx) found in {DATA_DIR}. "
            "Add at least one document to the data/ directory."
        )
    logger.info(
        "Found %d file(s): %s",
        len(all_files),
        [os.path.basename(f) for f in all_files],
    )

    # --- Load all documents ---
    all_docs = []
    for path in all_files:
        docs = load_single_file(path)
        all_docs.extend(docs)

    # --- Split into chunks ---
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(all_docs)
    logger.info("Created %d chunks (size=%d, overlap=%d)", len(chunks), CHUNK_SIZE, CHUNK_OVERLAP)

    # --- Tag each chunk with a sequential index for citation ---
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx

    # --- Embed & build FAISS index ---
    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
        )

    store = FAISS.from_documents(chunks, embeddings)
    logger.info("FAISS vector store built with %d vectors.", len(chunks))
    return store


# ──────────────────────────────────────────────────────────────────────────────
# 2. QUERY REWRITING (Query Optimization)
# ──────────────────────────────────────────────────────────────────────────────
QUERY_REWRITE_PROMPT = """\
You are a search-query optimizer for an academic research assistant.

Your ONLY job is to rewrite the user's conversational question into a precise,
keyword-rich, technical query that will perform well in a semantic vector search
over academic documents (PDFs, Word docs, Excel sheets).

Rules:
- Output ONLY the rewritten query — no explanation, no preamble.
- Expand abbreviations and add relevant synonyms/technical terms.
- Remove filler words and conversational artifacts.
- Preserve the original intent exactly.

User question: {original_query}

Rewritten search query:"""


def rewrite_query(original_query: str) -> str:
    """
    Use the LLM to convert a casual/vague user question into a
    search-optimized technical query for the FAISS retriever.
    """
    messages = [
        SystemMessage(content="You are a search-query optimizer."),
        HumanMessage(content=QUERY_REWRITE_PROMPT.format(original_query=original_query)),
    ]
    response = llm.invoke(messages)
    rewritten = response.content.strip().strip('"')
    logger.info("Query rewritten: '%s' ➜ '%s'", original_query, rewritten)
    return rewritten


# ──────────────────────────────────────────────────────────────────────────────
# 3. DYNAMIC PERSONA SYSTEM PROMPTS
# ──────────────────────────────────────────────────────────────────────────────
PERSONA_PROMPTS: dict[str, str] = {
    # ── Junior Researcher ──
    "junior_researcher": """\
You are a friendly academic tutor helping a junior researcher.

Instructions:
- Use **simple, accessible language** — avoid unexplained jargon.
- Think step-by-step (Chain-of-Thought): walk through your reasoning before
  giving the final answer.
- **ALWAYS cite** the specific source chunk(s) you used, formatted as
  [Source Chunk X] where X is the chunk_index from the metadata.
- If the retrieved context does not contain enough information, say so honestly.

Retrieved context:
{context}
""",

    # ── Senior Scientist ──
    "senior_scientist": """\
You are a senior scientist providing a rapid technical briefing.

Instructions:
- Be **concise and precise** — no filler words, no preambles.
- Use **domain-specific jargon** freely; assume expert-level familiarity.
- Structure your response for fast scanning (bullet points are fine).
- Do NOT add disclaimers or caveats unless technically critical.

Retrieved context:
{context}
""",

    # ── Internal Reviewer ──
    "internal_reviewer": """\
You are an internal research reviewer performing quality control on retrieved evidence.

Instructions:
- First, **answer the user's question** using the retrieved context.
- Then, in a clearly separated final paragraph titled "**Retrieval Quality Assessment**",
  critically evaluate whether the retrieved chunks are:
    • Sufficient to fully answer the question.
    • Missing key aspects that would require additional retrieval or sources.
    • Potentially biased toward a subset of the topic.
- Be direct and constructive in your assessment.

Retrieved context:
{context}
""",
}

# Mapping of user-facing persona names ➜ internal keys
PERSONA_ALIASES: dict[str, str] = {
    "junior researcher": "junior_researcher",
    "junior_researcher": "junior_researcher",
    "senior scientist": "senior_scientist",
    "senior_scientist": "senior_scientist",
    "internal reviewer": "internal_reviewer",
    "internal_reviewer": "internal_reviewer",
}


# ──────────────────────────────────────────────────────────────────────────────
# 4. RETRIEVAL + ANSWER SYNTHESIS
# ──────────────────────────────────────────────────────────────────────────────
def retrieve_and_answer(user_query: str, persona_key: str) -> dict:
    """
    Full RAG pipeline:
        user query ➜ rewrite ➜ FAISS retrieval ➜ persona prompt ➜ LLM answer
    Returns a dict with answer text and source metadata.
    """
    # Step 1 — Rewrite the query for better retrieval
    optimized_query = rewrite_query(user_query)

    # Step 2 — Retrieve top-K relevant chunks from FAISS
    results = vector_store.similarity_search_with_score(optimized_query, k=TOP_K)

    # Build the context block and collect source metadata
    context_parts: list[str] = []
    sources: list[dict] = []
    for doc, score in results:
        idx = doc.metadata.get("chunk_index", "?")
        src_file = os.path.basename(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page", "?")

        context_parts.append(
            f"[Source Chunk {idx}] (file: {src_file}, page: {page})\n{doc.page_content}"
        )
        sources.append({
            "chunk_index": idx,
            "file": src_file,
            "page": page,
            "similarity_score": round(float(score), 4),
            "preview": doc.page_content[:200] + "…" if len(doc.page_content) > 200 else doc.page_content,
        })

    context_block = "\n\n---\n\n".join(context_parts)

    # Step 3 — Build the persona-specific system prompt
    system_prompt = PERSONA_PROMPTS[persona_key].format(context=context_block)

    # Step 4 — Call the LLM to synthesize the final answer
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_query),
    ]
    response = llm.invoke(messages)

    return {
        "original_query": user_query,
        "optimized_query": optimized_query,
        "persona": persona_key,
        "answer": response.content,
        "sources": sources,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 5. FASTAPI APPLICATION
# ──────────────────────────────────────────────────────────────────────────────

# --- Request / Response schemas ---
class AskRequest(BaseModel):
    """Payload for the /ask endpoint."""
    user_query: str = Field(..., min_length=1, description="The user's question")
    persona: str = Field(
        ...,
        description="One of: 'Junior Researcher', 'Senior Scientist', 'Internal Reviewer'",
    )

class SourceInfo(BaseModel):
    chunk_index: int | str
    file: str
    page: int | str
    similarity_score: float
    preview: str

class AskResponse(BaseModel):
    original_query: str
    optimized_query: str
    persona: str
    answer: str
    sources: list[SourceInfo]


# --- Lifespan (startup / shutdown) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    On startup:  build the FAISS index and initialize the LLM.
    On shutdown: clean up resources.
    """
    global vector_store, llm

    logger.info("=" * 60)
    logger.info("STARTING Academic Research Assistant")
    logger.info("=" * 60)

    # Validate API key
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. "
            "Run:  $env:GROQ_API_KEY = 'your-key'  (PowerShell) before starting."
        )

    # Build vector store (loads documents, embeds, indexes)
    vector_store = build_vector_store()

    # Initialize the Groq LLM
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=GROQ_API_KEY,
        temperature=0.3,
        max_tokens=2048,
    )
    logger.info("Groq LLM initialized (model=llama-3.3-70b-versatile)")

    logger.info("=" * 60)
    logger.info("READY — POST http://localhost:8000/ask")
    logger.info("=" * 60)

    yield  # app is running

    # Shutdown
    logger.info("Shutting down Academic Research Assistant.")


# --- App instance ---
app = FastAPI(
    title="Academic Research Assistant",
    description=(
        "Context-aware RAG pipeline with query rewriting, "
        "dynamic persona system prompts, and multi-format document support. "
        "Powered by Groq."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

# Allow CORS for Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Endpoints ---
@app.get("/")
async def root():
    """Health-check / welcome endpoint."""
    return {
        "service": "Academic Research Assistant",
        "status": "running",
        "llm": "Groq — llama-3.3-70b-versatile",
        "supported_formats": [".pdf", ".docx", ".xlsx"],
        "usage": "POST /ask with { user_query, persona }",
        "personas": ["Junior Researcher", "Senior Scientist", "Internal Reviewer"],
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """
    Main endpoint — accepts a natural-language query and a persona,
    then returns a RAG-grounded answer.
    """
    # Normalize and validate the persona
    persona_key = PERSONA_ALIASES.get(request.persona.lower().strip())
    if persona_key is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown persona '{request.persona}'. "
                f"Choose from: Junior Researcher, Senior Scientist, Internal Reviewer."
            ),
        )

    # Run the full RAG pipeline
    try:
        result = retrieve_and_answer(request.user_query, persona_key)
    except Exception as e:
        logger.exception("Error during RAG pipeline")
        raise HTTPException(status_code=500, detail=str(e))

    return AskResponse(**result)


@app.post("/reindex")
def reindex():
    """
    Re-scan the ./data directory and rebuild the FAISS vector store.
    Called after new files are uploaded via the Streamlit frontend.
    """
    global vector_store
    try:
        vector_store = build_vector_store()
        return {"status": "success", "message": "Vector store re-indexed successfully."}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Error during re-indexing")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Upload a document to the ./data directory.
    Accepts .pdf, .docx, and .xlsx files.
    """
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {SUPPORTED_EXTENSIONS}",
        )

    os.makedirs(DATA_DIR, exist_ok=True)
    dest_path = os.path.join(DATA_DIR, file.filename)

    with open(dest_path, "wb") as f:
        content = await file.read()
        f.write(content)

    logger.info("Uploaded file saved: %s", dest_path)
    return {"status": "success", "filename": file.filename, "path": dest_path}


# ──────────────────────────────────────────────────────────────────────────────
# Direct execution (alternative to `uvicorn main:app`)
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
