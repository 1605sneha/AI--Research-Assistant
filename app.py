# ==========================================
# AI Research Assistant - Advanced UI
# Streamlit + RAG + OCR
# ==========================================

import os
import tempfile
import streamlit as st

from ragline import load_vector_store
from prompts import extract_text_with_ocr
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="📚",
    layout="wide"
)

# -----------------------------
# CUSTOM CSS (Professional Look)
# -----------------------------
st.markdown("""
<style>
.main {
    background-color: #0f172a;
}
h1, h2, h3 {
    color: white;
}
.stChatMessage {
    background-color: #1e293b;
    border-radius: 10px;
    padding: 10px;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# SESSION STATE
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None


# -----------------------------
# SIDEBAR
# -----------------------------
with st.sidebar:
    st.title("⚙ Settings")

    model_name = st.selectbox(
        "Choose Model",
        ["phi3", "llama3"]
    )

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"]
    )

    if st.button("🧹 Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    if st.button("🔄 Reset System"):
        st.session_state.vectorstore = None
        st.session_state.messages = []
        if os.path.exists("vectorstore"):
            import shutil
            shutil.rmtree("vectorstore")
        st.success("System Reset!")


# -----------------------------
# MAIN TITLE
# -----------------------------
st.title("📚 AI Research Assistant")
st.caption("Advanced OCR + RAG System with Persistent Memory")


# -----------------------------
# PROCESS PDF
# -----------------------------
if uploaded_file is not None:

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        file_path = tmp.name

    with st.spinner("Extracting text..."):

        documents = extract_text_with_ocr(file_path)

        if documents:

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,
                chunk_overlap=150
            )

            split_docs = splitter.split_documents(documents)

            st.session_state.vectorstore = create_or_load_vectorstore(split_docs)

            st.success("Document Indexed Successfully!")

        else:
            st.error("No text found in document.")


# -----------------------------
# CHAT INTERFACE
# -----------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])


question = st.chat_input("Ask something about the document...")

if question:

    if st.session_state.vectorstore is None:
        st.warning("Please upload and process a PDF first.")
        st.stop()

    # Save user message
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.write(question)

    # Build RAG
    retriever = st.session_state.vectorstore.as_retriever(k=4)

    llm = ChatOllama(model=model_name, temperature=0)

    prompt = ChatPromptTemplate.from_template("""
You are a professional AI research assistant.

Use ONLY the given context.

Context:
{context}

Question:
{question}

Answer in structured format.
""")

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = rag_chain.invoke(question)
            st.write(answer)

    # Save assistant message
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )