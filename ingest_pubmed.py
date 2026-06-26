# ingest_pubmed.py
from datasets import load_dataset
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def main():
    # 1. Download the PubMed QA dataset (1,000 labeled samples)
    print("Downloading PubMed QA from Hugging Face...")
    dataset = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")

    # 2. Convert to LangChain Document Format
    # We combine the question and the abstract for better context retrieval
    documents = []
    print("Processing abstracts into documents...")
    for entry in dataset.select(range(1000)):  # We take the first 1000 for efficiency
        # Combine the context (abstract) into a single string
        abstract_text = " ".join(entry['context']['contexts'])
        
        # Create a document with the abstract and useful metadata
        doc = Document(
            page_content=f"Question: {entry['question']}\nAbstract: {abstract_text}",
            metadata={
             "source_type": "pubmed",
             "source_id": f"PMID:{entry['pubid']}",
             "title": entry["question"],
             "year": "2024",
             "url": f"https://pubmed.ncbi.nlm.nih.gov/{entry['pubid']}/"
          }
        )
        documents.append(doc)

    # 3. Split into manageable chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=80)
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} searchable chunks.")

    # 4. Embed and Store
    print("Generating embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    
    Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./medical_db/pubmed"
    )
    print("Success! Your database is now primed with real PubMed data.")

if __name__ == "__main__":
    main()

