"""
Academic Research Assistant — Streamlit Frontend
=================================================
A modern chat interface for the FastAPI RAG backend.

Run:
    streamlit run app.py
"""

import streamlit as st
import requests
import os

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

PERSONAS = ["Junior Researcher", "Senior Scientist", "Internal Reviewer"]
PERSONA_ICONS = {
    "Junior Researcher": "🎓",
    "Senior Scientist": "🔬",
    "Internal Reviewer": "📋",
}
PERSONA_DESCRIPTIONS = {
    "Junior Researcher": "Simple, step-by-step explanations with citations",
    "Senior Scientist": "Concise, technical briefings for experts",
    "Internal Reviewer": "Answers with retrieval quality assessment",
}

ACCEPTED_TYPES = ["pdf", "docx", "xlsx"]
ACCEPTED_MIME = [
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
]


# ──────────────────────────────────────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Academic Research Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ──────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* -- Global -- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* -- Header -- */
    .main-header {
        background-color: #1e293b;
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        color: white;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
        border: 1px solid #334155;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.8rem;
        font-weight: 600;
        letter-spacing: -0.5px;
        color: #f8fafc;
    }
    .main-header p {
        margin: 0.3rem 0 0 0;
        color: #94a3b8;
        font-size: 0.95rem;
        font-weight: 400;
    }

    /* -- Sidebar -- */
    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #1e293b;
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3,
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown label {
        color: #f1f5f9 !important;
    }

    /* -- Source cards -- */
    .source-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.5rem;
        font-size: 0.85rem;
        color: #334155;
    }
    .source-card .source-file {
        font-weight: 600;
        color: #0f172a;
    }
    .source-card .source-score {
        color: #64748b;
        font-size: 0.78rem;
    }

    /* -- Status badges -- */
    .status-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .status-online {
        background-color: #dcfce7;
        color: #166534;
        border: 1px solid #bbf7d0;
    }
    .status-offline {
        background-color: #fee2e2;
        color: #991b1b;
        border: 1px solid #fecaca;
    }

    /* -- Upload success -- */
    .upload-success {
        background-color: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 8px;
        padding: 0.7rem 1rem;
        margin: 0.4rem 0;
        font-size: 0.85rem;
        color: #166534;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Session State
# ──────────────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "persona" not in st.session_state:
    st.session_state.persona = PERSONAS[0]


# ──────────────────────────────────────────────────────────────────────────────
# Helper Functions
# ──────────────────────────────────────────────────────────────────────────────
def check_backend_health() -> bool:
    """Check if the FastAPI backend is reachable."""
    try:
        r = requests.get(f"{BACKEND_URL}/", timeout=5)
        return r.status_code == 200
    except requests.RequestException:
        return False


def upload_file_to_backend(uploaded_file) -> dict | None:
    """Upload a file to the FastAPI /upload endpoint."""
    try:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        r = requests.post(f"{BACKEND_URL}/upload", files=files, timeout=30)
        if r.status_code == 200:
            return r.json()
        else:
            st.error(f"Upload failed: {r.json().get('detail', r.text)}")
            return None
    except requests.RequestException:
        st.error("❌ Cannot connect to backend. Is the FastAPI server running?")
        return None


def trigger_reindex() -> bool:
    """Tell the backend to rebuild the FAISS vector store."""
    try:
        r = requests.post(f"{BACKEND_URL}/reindex", timeout=120)
        return r.status_code == 200
    except requests.RequestException:
        return False


def ask_backend(query: str, persona: str) -> dict | None:
    """Send a query to the /ask endpoint."""
    try:
        payload = {"user_query": query, "persona": persona}
        r = requests.post(f"{BACKEND_URL}/ask", json=payload, timeout=120)
        if r.status_code == 200:
            return r.json()
        else:
            st.error(f"Error: {r.json().get('detail', r.text)}")
            return None
    except requests.RequestException:
        st.error("❌ Cannot connect to backend. Is the FastAPI server running?")
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📚 Research Assistant")
    st.markdown("---")

    # -- Backend status --
    is_online = check_backend_health()
    if is_online:
        st.markdown(
            '<span class="status-badge status-online">● Backend Online</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-badge status-offline">● Backend Offline</span>',
            unsafe_allow_html=True,
        )
        st.caption("Start the backend: `uvicorn main:app --port 8000`")

    st.markdown("---")

    # -- Persona selector --
    st.markdown("### 🎭 Persona")
    selected_persona = st.radio(
        "Choose response style:",
        PERSONAS,
        index=PERSONAS.index(st.session_state.persona),
        label_visibility="collapsed",
    )
    st.session_state.persona = selected_persona
    icon = PERSONA_ICONS[selected_persona]
    desc = PERSONA_DESCRIPTIONS[selected_persona]
    st.caption(f"{icon} {desc}")

    st.markdown("---")

    # -- File uploader --
    st.markdown("### 📁 Upload Documents")
    st.caption("Supported: PDF, DOCX, XLSX")

    uploaded_files = st.file_uploader(
        "Drop files here",
        type=ACCEPTED_TYPES,
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        if st.button("📤 Upload & Index", use_container_width=True, type="primary"):
            upload_count = 0
            with st.spinner("Uploading files..."):
                for uf in uploaded_files:
                    result = upload_file_to_backend(uf)
                    if result:
                        st.markdown(
                            f'<div class="upload-success">✅ {uf.name}</div>',
                            unsafe_allow_html=True,
                        )
                        upload_count += 1

            if upload_count > 0:
                with st.spinner("🔄 Re-indexing vector store..."):
                    success = trigger_reindex()
                if success:
                    st.success(f"🎉 {upload_count} file(s) indexed successfully!")
                else:
                    st.error("Re-indexing failed. Check the backend logs.")

    st.markdown("---")

    # -- Clear chat --
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.caption("Powered by **Groq** · llama-3.3-70b")


# ──────────────────────────────────────────────────────────────────────────────
# Main Chat Area
# ──────────────────────────────────────────────────────────────────────────────

# Header
st.markdown("""
<div class="main-header">
    <h1>📚 Academic Research Assistant</h1>
    <p>Ask questions about your documents — powered by RAG</p>
</div>
""", unsafe_allow_html=True)

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=msg.get("avatar")):
        st.markdown(msg["content"])

        # Show sources if present
        if msg.get("sources"):
            with st.expander("📑 View Sources", expanded=False):
                for src in msg["sources"]:
                    st.markdown(
                        f'<div class="source-card">'
                        f'<span class="source-file">📄 {src["file"]}</span> · '
                        f'Page {src["page"]} · Chunk #{src["chunk_index"]}<br>'
                        f'<span class="source-score">Similarity: {src["similarity_score"]}</span><br>'
                        f'<em>{src["preview"][:150]}...</em>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

# Chat input
if prompt := st.chat_input("Ask a question about your research documents..."):

    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
        "avatar": "👤",
    })
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # Get response from backend
    with st.chat_message("assistant", avatar="🤖"):
        if not is_online:
            error_msg = "❌ The backend is offline. Please start it with `uvicorn main:app --port 8000`."
            st.error(error_msg)
            st.session_state.messages.append({
                "role": "assistant",
                "content": error_msg,
                "avatar": "🤖",
            })
        else:
            with st.spinner("🔍 Searching documents & generating answer..."):
                result = ask_backend(prompt, st.session_state.persona)

            if result:
                # Display answer
                st.markdown(result["answer"])

                # Display sources
                if result.get("sources"):
                    with st.expander("📑 View Sources", expanded=False):
                        for src in result["sources"]:
                            st.markdown(
                                f'<div class="source-card">'
                                f'<span class="source-file">📄 {src["file"]}</span> · '
                                f'Page {src["page"]} · Chunk #{src["chunk_index"]}<br>'
                                f'<span class="source-score">Similarity: {src["similarity_score"]}</span><br>'
                                f'<em>{src["preview"][:150]}...</em>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

                # Display meta info
                st.caption(
                    f"🎭 {st.session_state.persona} · "
                    f"🔄 Optimized query: *{result.get('optimized_query', 'N/A')}*"
                )

                # Save to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "avatar": "🤖",
                    "sources": result.get("sources", []),
                })
            else:
                fallback = "⚠️ Something went wrong. Please check the backend logs."
                st.warning(fallback)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": fallback,
                    "avatar": "🤖",
                })
