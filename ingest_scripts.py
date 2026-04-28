import os
from langchain_community.document_loaders import PyPDFLoader # type: ignore
from langchain_text_splitters import RecursiveCharacterTextSplitter # type: ignore
from langchain_community.embeddings import HuggingFaceEmbeddings # type: ignore
from langchain_community.vectorstores import Chroma # type: ignore

# --- Configuration ---
# The names you provided
FILE_NAMES = ["1.pdf", "2.pdf", "3.pdf"]
CHROMA_PATH = "batman_chroma_db"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

def main():
    # 1. Initialize the embedding model
    # This model runs locally on your Mac
    print(f"Loading embedding model: {EMBEDDING_MODEL}...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # 2. Load and Split Documents
    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )

    for file_name in FILE_NAMES:
        if not os.path.exists(file_name):
            print(f"Skipping {file_name}: File not found.")
            continue
            
        print(f"Processing {file_name}...")
        loader = PyPDFLoader(file_name)
        pages = loader.load()
        
        # Split documents into chunks
        chunks = text_splitter.split_documents(pages)
        all_chunks.extend(chunks)
        print(f" - Created {len(chunks)} chunks.")

    if not all_chunks:
        print("No content found to index. Check your PDF files.")
        return

    # 3. Create and Persist Database
    print(f"\nIndexing {len(all_chunks)} total chunks into ChromaDB...")
    
    # This creates the vector store in the current directory
    db = Chroma.from_documents(
        documents=all_chunks, 
        embedding=embeddings, 
        persist_directory=CHROMA_PATH
    )
    
    print(f"Success! Database saved to folder: {CHROMA_PATH}")

if __name__ == "__main__":
    main()