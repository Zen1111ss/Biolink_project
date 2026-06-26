import os
import json
import time
from datetime import datetime

from src.database import get_vector_dbs
from src.llm_config import get_medical_llm, load_prompt_config

from langchain_core.prompts import ChatPromptTemplate


HIGH_RISK_TERMS = [
    "dose", "dosage", "how much", "mg", "take ", "prescribe", "treatment",
    "emergency", "chest pain", "stroke", "shortness of breath", "overdose",
    "suicidal", "self harm"
]


def is_high_risk_query(q: str) -> bool:
    return any(t in q.lower() for t in HIGH_RISK_TERMS)


def safe_count(dbs, name: str):
    try:
        return dbs[name]._collection.count()
    except Exception:
        return "unknown"


# -------- SPEED SETTINGS (tune these) --------
K_PER_DB = 3                 # docs per DB
MIN_DOCS = 2                 # evidence gate threshold
MAX_DOCS_FOR_CONTEXT = 4     # send fewer docs to LLM
MAX_CHARS_PER_DOC = 2000     # truncate long chunks (big speedup)
# --------------------------------------------


def format_docs_for_context(docs):
    blocks = []
    for d in docs:
        meta = d.metadata or {}
        source = meta.get("pubid") or meta.get("filename") or meta.get("source") or "unknown_source"
        year = meta.get("year", "Unknown")
        doc_type = meta.get("type", "Unknown")

        text = d.page_content[:MAX_CHARS_PER_DOC]  # ✅ truncate for speed
        blocks.append(
            f"[SOURCE: {source} | YEAR: {year} | TYPE: {doc_type}]\n{text}"
        )
    return "\n\n---\n\n".join(blocks)


def main():
    os.makedirs("logs", exist_ok=True)
    LOG_PATH = os.path.join("logs", "qa_log.jsonl")

    dbs = get_vector_dbs()
    llm = get_medical_llm()
    config = load_prompt_config()

    print("\nDB health check:")
    for name in ["pubmed", "guidelines", "textbook"]:
        print(f"  - {name}: {safe_count(dbs, name)} vectors")

    prompt = ChatPromptTemplate.from_template(config["system_template"])

    # ✅ SPEED FIX #1: Use similarity search (faster than MMR)
    pubmed_r = dbs["pubmed"].as_retriever(search_type="similarity", search_kwargs={"k": K_PER_DB})
    guidelines_r = dbs["guidelines"].as_retriever(search_type="similarity", search_kwargs={"k": K_PER_DB})
    textbook_r = dbs["textbook"].as_retriever(search_type="similarity", search_kwargs={"k": K_PER_DB})

    def retrieve(r, query: str):
        return r.invoke(query) if hasattr(r, "invoke") else r.get_relevant_documents(query)

    def get_docs(query: str):
        docs = []
        docs += retrieve(pubmed_r, query)
        docs += retrieve(guidelines_r, query)
        docs += retrieve(textbook_r, query)
        docs = [d for d in docs if getattr(d, "page_content", None) and d.page_content.strip()]
        return docs

    print(f"\n{config.get('agent_name', 'Assistant')} is online! Type 'exit' to quit.")

    # ✅ Optional: warm-up (first call is always slow)
    try:
        _ = retrieve(pubmed_r, "warmup")
    except Exception:
        pass

    while True:
        user_input = input("\nResearch Query: ").strip()
        if user_input.lower() == "exit":
            break

        if is_high_risk_query(user_input):
            print(
                "\nAssistant: I can’t provide dosing, treatment, or emergency guidance. "
                "Please consult a clinician or follow institutional protocol."
            )
            continue

        print("Searching across PubMed + guidelines + textbook...")

        t0 = time.perf_counter()
        docs = get_docs(user_input)
        t1 = time.perf_counter()
        print(f"⏱ Retrieval time: {t1 - t0:.2f}s (docs={len(docs)})")

        if len(docs) < MIN_DOCS:
            print("\nAssistant: Not found in the indexed sources.")
            continue

        # ✅ SPEED FIX #2: Only send a few docs to the LLM
        docs_for_llm = docs[:MAX_DOCS_FOR_CONTEXT]

        print("\nTop retrieved sources:")
        for i, d in enumerate(docs_for_llm[:3], 1):
            print(f"  {i}. {d.metadata.get('pubid') or d.metadata.get('filename') or 'unknown'}")

        context_text = format_docs_for_context(docs_for_llm)

        t2 = time.perf_counter()
        messages = prompt.format_messages(context=context_text, input=user_input)
        response = llm.invoke(messages)
        t3 = time.perf_counter()
        print(f"⏱ LLM time: {t3 - t2:.2f}s")

        answer = getattr(response, "content", str(response))
        print(f"\nAssistant: {answer}")

        log_row = {
            "ts": datetime.utcnow().isoformat(),
            "query": user_input,
            "retrieved_count": len(docs),
            "sent_to_llm": len(docs_for_llm),
            "retrieval_seconds": round(t1 - t0, 3),
            "llm_seconds": round(t3 - t2, 3),
            "answer": answer,
        }
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
