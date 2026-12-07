from openai import OpenAI
from dotenv import load_dotenv
from chromadb import PersistentClient
from litellm import completion
from pydantic import BaseModel, Field
import re
from pathlib import Path
from rank_bm25 import BM25Okapi
from tenacity import retry, stop_after_attempt, wait_exponential

from . import memory
from .cache import SemanticCache, get_cache_collection


load_dotenv(override=True)

# MODEL = "openai/gpt-4.1-nano"
MODEL = "openai/gpt-4.1-mini"
DB_NAME = str(Path(__file__).parent.parent / "preprocessed_db")
KNOWLEDGE_BASE_PATH = Path(__file__).parent.parent / "knowledge-base"
SUMMARIES_PATH = Path(__file__).parent.parent / "summaries"

collection_name = "docs"
embedding_model = "text-embedding-3-large"
wait = wait_exponential(multiplier=1, min=2, max=10)

openai = OpenAI()

chroma = PersistentClient(path=DB_NAME)
collection = chroma.get_or_create_collection(collection_name)

RETRIEVAL_K = 20
RRF_K = 60  # reciprocal-rank-fusion constant; 60 is the standard default
FINAL_K = 10
REWRITE_HISTORY = 6  # messages of history used to rewrite the query
MIN_CHUNKS = 3  # fewest chunks to keep when shrinking an oversized prompt

SYSTEM_PROMPT = """
You are a knowledgeable, friendly assistant representing the company Insurellm.
You are chatting with a user about Insurellm.
Your answer will be evaluated for accuracy, relevance and completeness, so make sure it only answers the question and fully answers it.
If you don't know the answer, say so.
For context, here are specific extracts from the Knowledge Base that might be directly relevant to the user's question:
{context}

With this context, please answer the user's question. Be accurate, relevant and complete.
"""


class Result(BaseModel):
    page_content: str
    metadata: dict


class RankOrder(BaseModel):
    order: list[int] = Field(
        description="The order of relevance of chunks, from most relevant to least relevant, by chunk id number"
    )


@retry(wait=wait, stop=stop_after_attempt(2), reraise=True)
def rerank(question, chunks):
    system_prompt = """
You are a document re-ranker.
You are provided with a question and a list of relevant chunks of text from a query of a knowledge base.
The chunks are provided in the order they were retrieved; this should be approximately ordered by relevance, but you may be able to improve on that.
You must rank order the provided chunks by relevance to the question, with the most relevant chunk first.
Reply only with the list of ranked chunk ids, nothing else. Include all the chunk ids you are provided with, reranked.
"""
    user_prompt = f"The user has asked the following question:\n\n{question}\n\nOrder all the chunks of text by relevance to the question, from most relevant to least relevant. Include all the chunk ids you are provided with, reranked.\n\n"
    user_prompt += "Here are the chunks:\n\n"
    for index, chunk in enumerate(chunks):
        user_prompt += f"# CHUNK ID: {index + 1}:\n\n{chunk.page_content}\n\n"
    user_prompt += "Reply only with the list of ranked chunk ids, nothing else."
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    response = completion(model=MODEL, messages=messages, response_format=RankOrder)
    reply = response.choices[0].message.content
    order = RankOrder.model_validate_json(reply).order
    return [chunks[i - 1] for i in order]


def make_rag_messages(question, history, chunks, summary=""):
    context = "\n\n".join(
        f"Extract from {chunk.metadata['source']}:\n{chunk.page_content}" for chunk in chunks
    )
    system_prompt = SYSTEM_PROMPT.format(context=context)
    if summary:
        system_prompt += f"\nSummary of the earlier part of this conversation:\n{summary}\n"
    return (
        [{"role": "system", "content": system_prompt}]
        + history
        + [{"role": "user", "content": question}]
    )


@retry(wait=wait, stop=stop_after_attempt(2), reraise=True)
def rewrite_query(question, history=None):
    """Rewrite the user's question to be a more specific question that is more likely to surface relevant content in the Knowledge Base."""
    if history is None:
        history = []

    message = f"""
You are in a conversation with a user.
You are about to look up information in a Knowledge Base to answer the user's question.

This is the history of your conversation so far with the user:
{history}

And this is the user's current question:
{question}

Since the conversation is contextual, understand the meaning of the user question and add details based on the history.
Condense everything in a single contextually-rich VERY short and specific question, most likely to surface content.

EXAMPLE:
user: Who is the founder? -> Query: who is the founder?
assistant: The founder is FooBar
user: What role covers? -> Query: What role FooBar covers?
...

IMPORTANT: Respond ONLY with the precise knowledgebase query, nothing else.
"""
    response = completion(model=MODEL, messages=[{"role": "system", "content": message}])
    return response.choices[0].message.content


def merge_chunks(chunks, reranked):
    merged = chunks[:]
    existing = [chunk.page_content for chunk in chunks]
    for chunk in reranked:
        if chunk.page_content not in existing:
            merged.append(chunk)
    return merged


STOPWORDS = set(
    "a an and are as at be but by can do does did for from has have how i in is it its me my "
    "of on or our that the their them they this to us was we were what when where which who "
    "whom why will with you your about tell give show".split()
)


def tokenize(text):
    """Lowercase word tokens without filler words, so BM25 matches on meaningful terms."""
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


def build_keyword_index():
    """Load every chunk from Chroma once and index it for BM25 keyword search."""
    data = collection.get(include=["documents", "metadatas"])
    ids, docs, metas = data["ids"], data["documents"], data["metadatas"]
    bm25 = BM25Okapi([tokenize(doc) for doc in docs]) if docs else None
    return bm25, ids, docs, metas


semantic_cache = SemanticCache(get_cache_collection(chroma))

bm25_index, bm25_ids, bm25_docs, bm25_metas = build_keyword_index()


def semantic_search(question, k=RETRIEVAL_K):
    """Vector search: ranked list of (chunk_id, text, metadata)."""
    query = openai.embeddings.create(model=embedding_model, input=[question]).data[0].embedding
    r = collection.query(query_embeddings=[query], n_results=k)
    return list(zip(r["ids"][0], r["documents"][0], r["metadatas"][0]))


def keyword_search(question, k=RETRIEVAL_K):
    """BM25 search: ranked list of (chunk_id, text, metadata). Great for names and exact terms."""
    if bm25_index is None:
        return []
    scores = bm25_index.get_scores(tokenize(question))
    top = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:k]
    return [(bm25_ids[i], bm25_docs[i], bm25_metas[i]) for i in top if scores[i] > 0]


def fetch_context_unranked(question):
    """Hybrid search: fuse semantic and keyword rankings with reciprocal rank fusion."""
    fused, items = {}, {}
    for ranking in (semantic_search(question), keyword_search(question)):
        for rank, (chunk_id, text, meta) in enumerate(ranking):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
            items[chunk_id] = (text, meta)
    best = sorted(fused, key=fused.get, reverse=True)[:RETRIEVAL_K]
    return [Result(page_content=items[i][0], metadata=items[i][1]) for i in best]


def fetch_context(original_question, history=None):
    recent = (history or [])[-REWRITE_HISTORY:]
    rewritten_question = rewrite_query(original_question, recent)
    print(rewritten_question)
    chunks1 = fetch_context_unranked(original_question)
    chunks2 = fetch_context_unranked(rewritten_question)
    chunks = merge_chunks(chunks1, chunks2)
    reranked = rerank(original_question, chunks)
    return reranked[:FINAL_K]


@retry(wait=wait, stop=stop_after_attempt(2), reraise=True)
def answer_question(
    question: str, history: list[dict] | None = None, summary: str = "", compactor=None
) -> tuple[str, list]:
    """
    Answer a question using RAG and return the answer and the retrieved context.

    The whole prompt (system prompt, summary, history, retrieved chunks, question) must fit in
    memory.MAX_PROMPT_TOKENS. If it does not, `compactor(fixed_tokens)` is asked to fold older
    history into the summary; if it still does not fit, the least relevant chunks are dropped.
    """
    history = history or []

    # Only standalone questions are cached: with history, the same words can mean different things.
    cache_embedding = None
    if not history:
        try:
            cache_embedding = (
                openai.embeddings.create(model=embedding_model, input=[question]).data[0].embedding
            )
            hit = semantic_cache.lookup(cache_embedding)
            if hit:
                answer, chunk_dicts = hit
                print("semantic cache hit")
                return answer, [Result(**c) for c in chunk_dicts]
        except Exception as e:  # the cache must never break answering
            print(f"semantic cache lookup failed: {e!r}")

    chunks = fetch_context(question, history)
    messages = make_rag_messages(question, history, chunks, summary)

    if memory.count_messages(messages) > memory.MAX_PROMPT_TOKENS:
        if compactor and history:
            fixed = memory.count_messages(make_rag_messages(question, [], chunks))
            history, summary = compactor(fixed)
            messages = make_rag_messages(question, history, chunks, summary)
        while memory.count_messages(messages) > memory.MAX_PROMPT_TOKENS and len(chunks) > MIN_CHUNKS:
            chunks = chunks[:-1]
            messages = make_rag_messages(question, history, chunks, summary)

    response = completion(model=MODEL, messages=messages)
    answer = response.choices[0].message.content
    if cache_embedding is not None:
        try:
            semantic_cache.store(cache_embedding, question, answer, [c.model_dump() for c in chunks])
        except Exception as e:
            print(f"semantic cache store failed: {e!r}")
    return answer, chunks
