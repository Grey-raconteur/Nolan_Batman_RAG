# Nolan_Batman_RAG 🦇

A local Retrieval-Augmented Generation (RAG) pipeline designed to analyze and answer questions about Christopher Nolan's Batman trilogy scripts using **LangChain**, **HuggingFace**, and **ChromaDB**.

## Features
- **Local Embeddings:** Optimized with `all-MiniLM-L6-v2`.
- **Local LLM:** Powered by `microsoft/Phi-3-mini-4k-instruct` via PyTorch with MPS (Metal) acceleration for Apple Silicon.
- **Vector Store:** Efficient local persistence using ChromaDB.

## Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Grey-raconteur/Nolan_Batman_RAG.git](https://github.com/Grey-raconteur/Nolan_Batman_RAG.git)
   cd Nolan_Batman_RAG