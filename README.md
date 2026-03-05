Here is a **clean, professional, GitHub-ready README** for your project. It is structured the way recruiters and reviewers expect when they open a repository. You can paste this directly into `README.md`.

---

# 📚 AI Research Assistant

### OCR-Enabled Retrieval Augmented Generation (RAG) System

AI Research Assistant is a document intelligence system that allows users to upload PDF documents and ask questions about their content through a conversational interface.

The system uses **Retrieval Augmented Generation (RAG)** to retrieve relevant information from documents and generate accurate answers using a locally hosted Large Language Model via **Ollama**.

It also supports **OCR extraction for scanned PDFs**, making it capable of processing both text-based and image-based documents.

---

# 🚀 Features

* 📄 Upload and analyze PDF documents
* 🔎 Semantic search using vector embeddings
* 🧠 Retrieval Augmented Generation (RAG) pipeline
* 🖼 OCR support for scanned/image-based PDFs
* 💬 Interactive chat interface using Streamlit
* 📚 Context-aware answers from document content
* 🔁 File re-upload support
* 💾 Persistent FAISS vector database
* 🔒 Fully local LLM execution using Ollama

---

# 🏗 System Architecture

```
User Query
     │
     ▼
PDF Upload (Streamlit UI)
     │
     ▼
Text Extraction
 ├─ PyPDFLoader (Text PDF)
 └─ Tesseract OCR (Scanned PDF)
     │
     ▼
Text Chunking
(RecursiveCharacterTextSplitter)
     │
     ▼
Embeddings Generation
(Ollama Embeddings)
     │
     ▼
Vector Storage
(FAISS Database)
     │
     ▼
Retriever
     │
     ▼
LLM Response
(ChatOllama)
     │
     ▼
Answer Returned to User
```

---

# 🛠 Tech Stack

| Technology                | Purpose                        |
| ------------------------- | ------------------------------ |
| **Python**                | Core programming language      |
| **LangChain**             | RAG pipeline and orchestration |
| **FAISS**                 | Vector similarity search       |
| **Ollama**                | Local LLM inference            |
| **Streamlit**             | Web interface                  |
| **Tesseract OCR**         | Extract text from scanned PDFs |
| **PyMuPDF / PyPDFLoader** | PDF text extraction            |

---

# 📂 Project Structure

```
AI-Research-Assistant
│
├── app.py
│   Streamlit UI for user interaction
│
├── rag_pipeline.py
│   Handles document processing, embeddings, and vector store
│
├── ocr.py
│   OCR extraction for scanned PDFs
│
├── requirements.txt
│   Project dependencies
│
└── vectorstore/
    Stored FAISS index for document embeddings
```

---

# ⚙ Installation

## 1️⃣ Clone the Repository

```
git clone https://github.com/yourusername/AI-Research-Assistant.git
cd AI-Research-Assistant
```

---

## 2️⃣ Install Python Dependencies

```
pip install -r requirements.txt
```

---

## 3️⃣ Install Ollama

Download from:

[https://ollama.com](https://ollama.com)

Start the Ollama server:

```
ollama serve
```

---

## 4️⃣ Download Required Models

```
ollama pull phi3
ollama pull llama3
ollama pull nomic-embed-text
```

---

## 5️⃣ Install Tesseract OCR

Download:

[https://github.com/tesseract-ocr/tesseract](https://github.com/tesseract-ocr/tesseract)

Add the installation path in the OCR script if needed:

```
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
```

---

# ▶ Running the Application

Run the Streamlit interface:

```
streamlit run app.py
```

The application will open in your browser at:

```
http://localhost:8501
```

---

# 💡 How It Works

1. User uploads a PDF document
2. Text is extracted using **PyPDFLoader** or **OCR (Tesseract)**
3. Extracted text is split into smaller chunks
4. Embeddings are generated using **Ollama Embedding Model**
5. Chunks are stored in a **FAISS vector database**
6. When a question is asked, the system retrieves the most relevant chunks
7. The LLM generates an answer using the retrieved context

---

# 🎯 Use Cases

* Research paper analysis
* AI-powered document Q&A
* Legal or technical document search
* Academic research assistant
* Knowledge base chatbot

---

# 🔮 Future Improvements

* Multi-document knowledge base
* Source citation highlighting
* Hybrid search (keyword + semantic)
* User authentication
* Cloud deployment support
* Docker containerization

---

# 👩‍💻 Author

**Sneha Majumder**
Engineering Student | AI & Web Development Enthusiast

Passionate about building AI-powered systems and intelligent applications.

