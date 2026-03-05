from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOllama

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# =========================
# LOAD VECTOR STORE
# =========================

def load_vector_store(path="vector_store"):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return FAISS.load_local(
        path,
        embeddings,
        allow_dangerous_deserialization=True
    )


# =========================
# FORMAT DOCUMENTS
# =========================

def format_docs(docs):
    return "\n\n".join(
        f"Source: {doc.metadata.get('source')} | Page: {doc.metadata.get('page')}\n{doc.page_content}"
        for doc in docs
    )


# =========================
# BUILD RAG PIPELINE
# =========================

def build_rag(vector_store):

    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    # 🔥 LOCAL LLM (NO API KEY NEEDED)
    llm = ChatOllama(
        model="llama3",   # Must match `ollama list`
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template("""
You are a research assistant.

Answer ONLY using the context below.
If the answer is not found in the context, say "Not found in documents."

Context:
{context}

Question:
{question}

Answer:
""")

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain, retriever


# =========================
# MAIN
# =========================

if __name__ == "__main__":

    print("🔄 Loading vector store...")
    vector_store = load_vector_store()

    print("🚀 Building RAG system...")
    rag_chain, retriever = build_rag(vector_store)

    print("🤖 RAG Ready! Type 'exit' to quit.\n")

    while True:
        query = input("Ask a question: ")

        if query.lower() == "exit":
            break

        answer = rag_chain.invoke(query)

        print("\n📌 Answer:\n")
        print(answer)

        print("\n📚 Sources:\n")
        docs = retriever.invoke(query)

        for doc in docs:
            print(
                f"- {doc.metadata.get('source')} "
                f"(Page {doc.metadata.get('page')})"
            )

        print("\n" + "=" * 80 + "\n")