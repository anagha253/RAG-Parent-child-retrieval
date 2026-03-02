import uuid
from pathlib import Path
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_classic.storage import LocalFileStore

load_dotenv()
API_KEY = os.getenv("API_KEY")
# pdf ingestion 
PDF_PATH = "sample.pdf"  
DB_DIR = "./chroma_db"
fs = LocalFileStore("./parent_store")


def ingest_pdf(query):
    
    #load pdf
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()

    #parent chunks
    parent_splitter =  RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)

    #child chunks
    child_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    #embedding 
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", api_key=API_KEY)

    #create vector store for child chunks
    vectorstore = Chroma(
        collection_name="split_parents",
        embedding_function=embeddings,
        persist_directory=DB_DIR
    )

    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        byte_store=fs,            
        child_splitter=child_splitter,
        parent_splitter=parent_splitter,
    )

    print(f"Ingesting {PDF_PATH}...")
    retriever.add_documents(docs, ids=None)
    print("Ingestion complete. Vector DB and Docstore created.")

    results = retriever.invoke(query)

    if results:
        first_result = results[0]
        print(f"Result Count: {len(results)}")
        print(f"Character Length of First Result: {len(first_result.page_content)}")
        print("-" * 30)
        print("PREVIEW OF RETRIEVED TEXT:")
        print(first_result.page_content[:500] + "...") 
        print("-" * 30)
        if len(first_result.page_content) > 1000:
            print("✅ SUCCESS: Parent chunk retrieved.")
        else:
            print("⚠️ WARNING: Only child chunk retrieved. Check your storage logic.")
    else:
        print("❌ FAILED: No results found. Did you run ingest.py first?")





if __name__ == "__main__":
    query = "How did author developed habits"
    ingest_pdf(query)

