"""Semantic cache: reuse a stored answer when a new question means the same as an earlier one."""

import hashlib
import json
import time

CACHE_COLLECTION = "answer_cache"
SIMILARITY_THRESHOLD = 0.92  # cosine similarity needed for a hit; raise it to be stricter
MAX_AGE_SECONDS = 7 * 24 * 3600  # entries older than this are ignored


def get_cache_collection(chroma):
    return chroma.get_or_create_collection(CACHE_COLLECTION, metadata={"hnsw:space": "cosine"})


class SemanticCache:
    def __init__(self, collection, threshold=SIMILARITY_THRESHOLD, max_age=MAX_AGE_SECONDS):
        self.collection = collection
        self.threshold = threshold
        self.max_age = max_age

    def lookup(self, embedding):
        """Return (answer, chunk_dicts) for the closest cached question, or None."""
        if self.collection.count() == 0:
            return None
        r = self.collection.query(query_embeddings=[embedding], n_results=1)
        if not r["ids"][0]:
            return None
        similarity = 1.0 - r["distances"][0][0]
        meta = r["metadatas"][0][0]
        if similarity < self.threshold or time.time() - meta["created"] > self.max_age:
            return None
        return meta["answer"], json.loads(meta["chunks"])

    def store(self, embedding, question, answer, chunks):
        """chunks: list of dicts with page_content and metadata."""
        self.collection.upsert(
            ids=[hashlib.sha1(question.encode()).hexdigest()],
            embeddings=[embedding],
            documents=[question],
            metadatas=[{
                "answer": answer,
                "chunks": json.dumps(chunks),
                "created": time.time(),
            }],
        )

    def clear(self):
        existing = self.collection.get()["ids"]
        if existing:
            self.collection.delete(ids=existing)
