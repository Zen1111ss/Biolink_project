
from src.database import get_vector_db
from src.llm_config import get_medical_llm, load_prompt_config

# Modern 2026 Imports
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

def main():
    # 1. Setup our "Brain" and "Library"
    db = get_vector_db()
    llm = get_medical_llm()
    config = load_prompt_config()

    # 2. Define the System Prompt
    # Note: Modern templates use {input} instead of {question} by default
    system_prompt = ChatPromptTemplate.from_template(config['system_template'])

    # 3. Create the "Document Chain" (How documents are handled)
    combine_docs_chain = create_stuff_documents_chain(llm, system_prompt)

    # 4. Create the "Retrieval Chain" (The full pipeline)
    retrieval_chain = create_retrieval_chain(
        db.as_retriever(search_kwargs={"k": 3}), 
        combine_docs_chain
    )

    print(f"\n{config['agent_name']} is online! Type 'exit' to quit.")
    
    while True:
        user_input = input("\nResearch Query: ")
        if user_input.lower() == 'exit': break
        
        print(" Searching PubMed data...")
        
        # In the new standard, we pass a dictionary with "input"
        response = retrieval_chain.invoke({"input": user_input})
        
        # The answer is now stored in the "answer" key
        print(f"\nAssistant: {response['answer']}")

if __name__ == "__main__":
    main()