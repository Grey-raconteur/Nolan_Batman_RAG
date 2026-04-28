import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from langchain_huggingface import HuggingFacePipeline, HuggingFaceEmbeddings # type: ignore
from langchain_community.vectorstores import Chroma # type: ignore
from langchain_classic.chains import create_retrieval_chain # type: ignore
from langchain_classic.chains.combine_documents import create_stuff_documents_chain # type: ignore
from langchain_core.prompts import ChatPromptTemplate # type: ignore

# --- Configuration ---
CHROMA_PATH = "batman_chroma_db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# Using a small, powerful model from Microsoft
MODEL_ID = "microsoft/Phi-3-mini-4k-instruct" 

def main():
    # 1. Setup Device (Optimized for your M5 Chip)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    # 2. Initialize Embeddings
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # 3. Load Vector Store
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

    # 4. Load LLM directly from Hugging Face
    print(f"Loading local LLM: {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    
    # Load model with 16-bit precision for Mac efficiency
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map=device
    )

    # Create a Hugging Face pipeline
    hf_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        temperature=0.1,
        top_p=0.9,
        repetition_penalty=1.1
    )

    # Wrap it in LangChain
    llm = HuggingFacePipeline(pipeline=hf_pipeline)

    # 5. Define Prompt & Chain
    system_prompt = (
        "You are a Batman film expert. Use the context to answer. "
        "Keep it concise. \n\nContext:\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    retriever = db.as_retriever(search_kwargs={"k": 3})
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, combine_docs_chain)

    # 6. Query
    print("\n--- Batman Script Assistant (HF Local) ---")
    while True:
        user_input = input("Question: ")
        if user_input.lower() in ['exit', 'quit']: break

        print("\nInference...")
        response = rag_chain.invoke({"input": user_input})
        
        print(f"\nANSWER:\n{response['answer']}")
        print(f"\nSOURCES: {[d.metadata.get('source') for d in response['context']]}")

if __name__ == "__main__":
    main()