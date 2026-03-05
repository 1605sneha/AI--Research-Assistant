import os
import logging
from typing import List, Dict

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


class EmbeddingPipeline:

    def __init__(self):
        self.embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150
        )

    def prepare_documents(self, extracted_data: List[Dict]) -> List[Document]:
        documents = []

        for item in extracted_data:
            doc = Document(
                page_content=item["text"],
                metadata={
                    "page": item["page"],
                    "source": item["source"]
                }
            )
            documents.append(doc)

        return documents

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        logging.info("Chunking documents...")
        chunked_docs = self.text_splitter.split_documents(documents)
        logging.info(f"Total chunks created: {len(chunked_docs)}")
        return chunked_docs

    def create_vector_store(self, chunked_docs: List[Document], save_path="vector_store"):
        logging.info("Creating embeddings and FAISS index...")
        vector_store = FAISS.from_documents(chunked_docs, self.embedding_model)

        if not os.path.exists(save_path):
            os.makedirs(save_path)

        vector_store.save_local(save_path)
        logging.info("Vector store saved successfully.")
        return vector_store

    def load_vector_store(self, load_path="vector_store"):
        logging.info("Loading existing vector store...")
        return FAISS.load_local(
            load_path,
            self.embedding_model,
            allow_dangerous_deserialization=True
        )
    # ====================================
# MAIN TEST BLOCK
# ====================================
if __name__ == "__main__":

    from ingest import extract_from_folder

    print("\n🔹 Step 1: Extracting PDF text...")
    extracted_data = extract_from_folder("data/")

    if not extracted_data:
        print("❌ No documents extracted. Check your PDF.")
        exit()

    print(f"✅ Extracted {len(extracted_data)} pages.\n")

    # Initialize pipeline
    pipeline = EmbeddingPipeline()

    print("🔹 Step 2: Preparing documents...")
    documents = pipeline.prepare_documents(extracted_data)

    print("🔹 Step 3: Chunking documents...")
    chunked_docs = pipeline.chunk_documents(documents)

    print("🔹 Step 4: Creating FAISS vector store...")
    vector_store = pipeline.create_vector_store(chunked_docs)

    print("✅ Embedding pipeline completed successfully!\n")

    # 🔎 Test similarity search
    print("🔹 Step 5: Testing similarity search...\n")

    query = input("Enter a test query: ")

    results = vector_store.similarity_search(query, k=3)

    print("\n🔍 Top 3 Results:\n")

    for i, result in enumerate(results):
        print(f"Result {i+1}")
        print("Source:", result.metadata.get("source"))
        print("Page:", result.metadata.get("page"))
        print("Text Preview:", result.page_content[:300])
        print("-" * 80)