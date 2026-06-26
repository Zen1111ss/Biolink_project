# src/database.py

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


def _embeddings():
    return HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")


def get_vector_dbs():
    embeddings = _embeddings()

    return {
        "pubmed": Chroma(
            persist_directory="./medical_db/pubmed",
            embedding_function=embeddings,
        ),
        "guidelines": Chroma(
            persist_directory="./medical_db/guidelines",
            embedding_function=embeddings,
        ),
        "textbook": Chroma(
            persist_directory="./medical_db/textbook",
            embedding_function=embeddings,
        ),
    }

