# Batman Trilogy RAG Assistant 🦇

A local Retrieval-Augmented Generation (RAG) pipeline designed to answer questions about the Batman film scripts using **LangChain**, **HuggingFace**, and **ChromaDB**.

## Features
- **Local Embeddings:** Uses `all-MiniLM-L6-v2` for vectorization.
- **Local LLM:** Integrated with `microsoft/Phi-3-mini-4k-instruct` via Hugging Face and PyTorch (MPS optimized for Apple Silicon).
- **Vector Store:** Persistent storage using ChromaDB.

## Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd Batman