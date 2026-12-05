import chromadb
import hashlib

from config.settings import CHROMA_DIR, COLLECTION_NAME


client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)


collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def store_documents(chunks, embeddings):

    if len(chunks) != len(embeddings):
        raise ValueError("Chunks and embeddings count mismatch")

    if not chunks:
        return

    sources = {
        item["metadata"].get("file_name") or item["metadata"].get("source")
        for item in chunks
        if item["metadata"].get("file_name") or item["metadata"].get("source")
    }
    for source in sources:
        collection.delete(where={"source": source})

    ids = []
    for item in chunks:
        metadata = item["metadata"]
        identity = (
            f'{metadata.get("document_id", metadata.get("source", ""))}|'
            f'{metadata.get("page", "")}|'
            f'{metadata.get("chunk_index", metadata.get("chunk_id", ""))}|'
            f'{item["text"]}'
        )
        ids.append(hashlib.sha256(identity.encode("utf-8")).hexdigest())

    collection.upsert(
        ids=ids,

        documents=[
            item["text"]
            for item in chunks
        ],

        embeddings=embeddings,

        metadatas=[
            {
                **item["metadata"],
                "file_name": item["metadata"].get("file_name") or item["metadata"].get("source"),
                "chunk_index": item["metadata"].get("chunk_index", item["metadata"].get("chunk_id", 0)),
            }
            for item in chunks
        ]
    )

    print(f"Stored {len(chunks)} chunks successfully")


def get_collection():

    return collection