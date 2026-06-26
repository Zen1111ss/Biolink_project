#import os
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

# 1. Initialize the Embedding Model (Medical-friendly)
# BGE-Small is fast and excellent for local RAG
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

# 2. Mock Medical Data (In a real app, you'd load PDFs/PubMed XML here)
medical_papers = [
    {
        "text": "Study shows that mixing Drug A and Drug B increases cardiotoxicity risks in elderly patients.",
        "metadata": {"source": "PMC12345", "year": 2023, "type": "Clinical Trial"}
    },
    {
        "text": "Recent Meta-analysis suggests Drug B is safe for use with common anticoagulants.",
        "metadata": {"source": "PMC67890", "year": 2021, "type": "Meta-Analysis"}
    }
]

# Create Document objects
docs = [Document(page_content=p["text"], metadata=p["metadata"]) for p in medical_papers]

# 3. Create and persist the Vector Database
# This creates a folder 'medical_db' on your computer to store the data
vector_db = vector_db = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory="./medical_db/textbook"
)

print(f"Successfully indexed {len(medical_papers)} papers to local DB.")

# 4. Quick Test Retrieval
query = "Is Drug B safe to use with other medications?"
results = vector_db.similarity_search(query, k=1)

print(f"\nTop Result: {results[0].page_content}")
print(f"Source: {results[0].metadata['source']}")

