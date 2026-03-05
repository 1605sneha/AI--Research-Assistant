# ==========================================
# AI Research Assistant
# OCR + RAG (Fully Working Version)
# No Poppler Required
# ==========================================

import os
import fitz  # PyMuPDF
import pytesseract
from PIL import Image

from langchain_core.documents import Document
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatOllama

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# 🔹 SET YOUR TESSERACT PATH HERE
pytesseract.pytesseract.tesseract_cmd = r"C:\Users\Sneha Majumder\new dependencie\tesseract.exe"


# ==========================================
# OCR EXTRACTION
# ==========================================
def extract_text_with_ocr(file_path):

    print("🔍 Running OCR...")

    doc = fitz.open(file_path)
    documents = []

    for page_number in range(len(doc)):

        page = doc.load_page(page_number)

        pix = page.get_pixmap(dpi=300)

        img = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        text = pytesseract.image_to_string(img)

        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={"page": page_number + 1}
                )
            )

    return documents


# ==========================================
# SPLIT DOCUMENTS
# ==========================================
def split_documents(documents):

    documents = [doc for doc in documents if doc.page_content.strip() != ""]

    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    return splitter.split_documents(documents)


# ==========================================
# CREATE VECTOR STORE
# ==========================================
def create_vector_store(docs):

    if not docs:
        raise ValueError("No text chunks found.")

    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    return FAISS.from_documents(docs, embeddings)


# ==========================================
# BUILD RAG SYSTEM
# ==========================================
def build_rag(vectorstore):

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    llm = ChatOllama(
        model="phi3",   # or llama3
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template("""
You are an AI Research Assistant.

Rules:
- Use ONLY the given context.
- If answer is not found, say:
"The provided context does not contain sufficient information."

Context:
{context}

Question:
{question}

Answer:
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

    return rag_chain


# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":

    file_path = r"C:\Users\Sneha Majumder\OneDrive\Desktop\AI-Research Assitant\data\Sample.pdf"

    if not os.path.exists(file_path):
        print("❌ File not found.")
        exit()

    print("📄 Starting OCR extraction...")

    documents = extract_text_with_ocr(file_path)

    print("OCR pages with text:", len(documents))

    if not documents:
        print("❌ OCR failed. Check Tesseract installation.")
        exit()

    print("✂ Splitting documents...")
    split_docs = split_documents(documents)

    print("Total chunks:", len(split_docs))

    if not split_docs:
        print("❌ No chunks created.")
        exit()

    print("🧠 Creating vector store...")
    vectorstore = create_vector_store(split_docs)

    print("🚀 Building RAG system...")
    rag_chain = build_rag(vectorstore)

    print("\n✅ AI Research Assistant Ready!\n")

    while True:

        query = input("Ask a question (or type 'exit'): ")

        if query.lower() == "exit":
            break

        response = rag_chain.invoke(query)

        print("\n🤖 Answer:\n")
        print(response)
        print("\n" + "-" * 80 + "\n")