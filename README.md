## Parent-Child Document Retrieval

This repository contains a production-grade implementation of a hierarchical Retrieval-Augmented Generation (RAG) system. Unlike "naive" RAG, this system decouples the **search units** (child chunks) from the **context units** (parent chunks) to ensure high retrieval precision without losing thematic context.



---
![System Architecture](./image.png)

---
## 🛠 The Engineering Problem: Context Dilution
Naive RAG systems split documents into arbitrary chunks. 
- **Small chunks** are great for finding specific facts but the LLM loses the "big picture."
- **Large chunks** provide great context but result in "blurry" embeddings that make retrieval inaccurate.

### The Solution: Parent-Child Decoupling
This project implements a **Hierarchical Retriever**:
1. **Child Chunks (500 tokens):** Small snippets optimized for semantic search.
2. **Parent Chunks (2000 tokens):** Large blocks that provide the full narrative context.
3. **The Switcheroo:** The system searches against the children but feeds the **parent** to the LLM.

---

## 🏗 System Architecture

The pipeline is built using a modular architecture to ensure scalability:

* **Ingestion:** Processes dense technical PDFs using `PyPDFLoader`.
* **Vector Store:** `ChromaDB` stores the child embeddings using Google's `gemini-embedding-001`.
* **Docstore:** A `LocalFileStore` acts as a persistent archive for the parent documents.
* **Retriever:** Uses `ParentDocumentRetriever` to manage the relationship mapping between vectors and raw text.



---

## 🚀 Quick Start

### 1. Environment Setup
Create a virtual environment and install dependencies:
```bash
python3 -m venv venv
source venv/bin/activate
pip install langchain langchain-google-genai langchain-chroma langchain-classic chromadb pypdf python-dotenv