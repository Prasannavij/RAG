from ingestion.document_loader import load_documents
from ingestion.text_splitter import create_chunks

from embeddings.embedding_model import generate_embeddings

from vectorstore.chroma_store import store_documents

from retrieval.retriever import retrieve_documents
from retrieval.reranker import DocumentReranker

from prompts.rag_prompt import create_rag_prompt

from generation.llm import generate_answer
from config.settings import TOP_K


class RAGPipeline:

    def __init__(self):

        self.reranker = DocumentReranker()

    def ingest(self, folder_path):

        print("Loading documents...")
        documents = load_documents(folder_path)
        print("Total pages:", len(documents))

        print("Creating chunks...")
        chunks = create_chunks(documents)
        print("Total chunks:", len(chunks))

        print("Generating embeddings...")
        embeddings = generate_embeddings([
            chunk["text"]
            for chunk in chunks
        ])
        print("Storing vectors...")
        stored_chunks = len(chunks)
        store_documents(chunks, embeddings)
        print("Ingestion completed!")

        sources = {
            chunk["metadata"].get("source")
            for chunk in chunks
            if chunk["metadata"].get("source")
        }
        return {
            "documents_loaded": len(sources),
            "pages_loaded": len(documents),
            "chunks_created": len(chunks),
            "chunks_stored": stored_chunks,
        }

    def ask_with_sources(self, query):

        print("Retrieving documents...")

        retrieved = retrieve_documents(query, top_k=TOP_K)

        if not retrieved:
            return {
                "answer": "I could not find relevant information in the documents.",
                "sources": []
            }

        print("Reranking documents...")

        ranked = self.reranker.rerank(
            query,
            retrieved,
            top_n=3
        )

        print("Generating prompt...")

        prompt = create_rag_prompt(query, ranked)

        print("Generating answer...")

        answer = generate_answer(prompt)

        return {
            "answer": answer,
            "sources": ranked
        }

    def ask(self, query):

        return self.ask_with_sources(query)["answer"]