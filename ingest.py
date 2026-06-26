import re
import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def clean_medical_text(text):
    text = re.sub(r'(?i)page\s+\d+\s+of\s+\d+', '', text)
    text = re.sub(r'\d+\s+\|\s+P\s+a\s+g\s+e', '', text)
    text = re.sub(r'Journal of .*? \d{4};.*?\d+', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.replace('•', '-').replace('▪', '-')
    return text.strip()

def main():
    # FIX B: absolute paths based on this script file location
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    PERSIST_DIR = os.path.join(BASE_DIR, "medical_db", "guidelines")

    print("Looking for PDFs in:", DATA_DIR)
    print("Persisting Chroma DB to:", PERSIST_DIR)

    os.makedirs(PERSIST_DIR, exist_ok=True)

    loader = PyPDFDirectoryLoader(DATA_DIR)
    raw_docs = loader.load()
    print(f"Loaded {len(raw_docs)} PDF pages")
    if len(raw_docs) == 0:
        print("No PDFs found. Put PDFs in the data/ folder next to ingest.py.")
        return

    print("Cleaning text noise...")
    for doc in raw_docs:
        doc.page_content = clean_medical_text(doc.page_content)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(raw_docs)
    chunks = [c for c in chunks if c.page_content and c.page_content.strip()]
    print(f"Chunks to index: {len(chunks)}")
    if not chunks:
        print("No chunks produced after cleaning/splitting.")
        return

    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR,
    )
    print("Cleaned and Indexed (guidelines DB).")

if __name__ == "__main__":
    main()
