from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
import os
import numpy as np
from typing import List, Optional
from langchain_community.embeddings import HuggingFaceEmbeddings
from llms import LLM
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

VECTOR_DIR = "data/faiss_index"
TEXT_PATH = "data/text/aboutPolarBears.txt"



class STEmbeddings(Embeddings):
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: Optional[str] = None,
        normalize: bool = True,
        batch_size: int = 32,
    ):
        self.model = SentenceTransformer(model_name, device=device)
        self.normalize = normalize
        self.batch_size = batch_size

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=self.normalize,
        )
        return vectors.astype(np.float32).tolist()

    def embed_query(self, text: str) -> List[float]:
        vector = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        )
        return vector.astype(np.float32).tolist()
VECTOR_DIR = "data/faiss_index"
TEXT_PATH = "data/text/aboutPolarBears.txt"



class STEmbeddings(Embeddings):
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: Optional[str] = None,
        normalize: bool = True,
        batch_size: int = 32,
    ):
        self.model = SentenceTransformer(model_name, device=device)
        self.normalize = normalize
        self.batch_size = batch_size

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=self.normalize,
        )
        return vectors.astype(np.float32).tolist()

    def embed_query(self, text: str) -> List[float]:
        vector = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        )
        return vector.astype(np.float32).tolist()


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

    for i, chunk in enumerate(document_chunks):
        chunk.metadata["chunk_index"] = i

    return document_chunks

def load_or_build_vectorStore(document_chunks, embeddings):
    if os.path.exists(VECTOR_DIR):
        print("Loading existing FAISS Index..")
        return FAISS.load_local(
            VECTOR_DIR,
            embeddings,
            allow_dangerous_deserialization=True
        )

    print("Building new FAISS index")
    
    vector_store = FAISS.from_documents(document_chunks, embeddings)
    os.makedirs(VECTOR_DIR, exist_ok=True)
    vector_store.save_local(VECTOR_DIR)
    print("SAVED FAISS Index")
    return vector_store

def retrieve(vector_store, question: str, k: int=4):
    return vector_store.similarity_search(question, k=k)


def build_prompt(question: str, retrieved_docs):
    context_blocks = []

    for d in retrieved_docs:
        source = d.metadata.get("source", "unknown")
        idx = d.metadata.get("chunk_index", "?")
        context_blocks.append(f"[source: {source} | chunk: {idx}]\n{d.page_content}")

    context_text = "\n\n---\n\n".join(context_blocks)

    prompt = f"""
You are a helpful assistant.
Answer the question using ONLY the context below.
If the answer is not in the context, say: "I don't know based on the provided context."

CONTEXT:
{context_text}

QUESTION:
{question}

ANSWER:
""".strip()

    return prompt


def answer_with_gemini(prompt: str):
    # Change "gemini-1.5-flash" to "models/gemini-1.5-flash"
    # llm = ChatGoogleGenerativeAI(
    # model="gemini-2.5-flash",
    # temperature=0,
    # max_retries=2,
    # )
    llm = LLM("meta-llama/llama-3.1-8b-instruct")
    response = llm.set_model().invoke(prompt)
    return response.content

def main():
    print("Hello from simplerag!")

    load_dotenv()
    
    embeddings = STEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    chunks = chunking()
    vector_store = load_or_build_vectorStore(chunks, embeddings)

    run = True
    while run:
        question = input("Ask your question" )

        if question.lower() == "exit":
            break;

        retrieved = retrieve(vector_store, question, k=4)

        # 5) Prompt + Gemini answer
        prompt = build_prompt(question, retrieved)
        answer = answer_with_gemini(prompt)

        print("\nAnswer:")
        print(answer)


if __name__ == "__main__":
    main()
