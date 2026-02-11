from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

"""
Rag Concept:

    - Load raw docs
    - Split into chunks
    - Embed chunks
    - Create persistent vector client
    - Create/get collection
    - Add ids + embeddings + metadata + text
    - Embed question
    - Query collection
    - Build prompt
    - Send to LLM

"""




# Setting up your LLM 
load_dotenv()
gemini_api_key = os.getenv("GEMINI_API_KEY")


def turn_into_documents(path: str):
    # a document is a data structure used in RAG. It contains page_content and meta_data about the document it is reading, ready to be processed.
    loader = TextLoader(path)
    documents = loader.load()
    return documents

def chunking():
    # Chunking them makes it easier to index and retrieve
    # Text is split into chunks of 500 characters with an overlap of 50 characters between chunks.
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    document_chunks = splitter.split_documents(turn_into_documents('data/text/aboutPolarBears.txt'))


def main():
    print("Hello from simplerag!")

if __name__ == "__main__":
    main()
