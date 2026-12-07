# ---------------------------------------------------------------------------
# Ingestion pipeline for a RAG knowledge base:
#   1. Load markdown files from disk
#   2. Ask an LLM to split each one into overlapping, enriched chunks
#   3. Embed the chunks and store them in a Chroma vector database
# ---------------------------------------------------------------------------

from pathlib import Path  # Object-oriented file paths
from openai import OpenAI  # Used here only for the embeddings API
from dotenv import load_dotenv  # Loads API keys from a .env file
from pydantic import BaseModel, Field  # Typed data models + structured-output schemas
from chromadb import PersistentClient  # Chroma vector DB that persists to disk
from tqdm import tqdm  # Progress bar
from litellm import completion  # Provider-agnostic chat completion call
from multiprocessing import Pool  # Run several LLM calls in parallel processes
from tenacity import retry, wait_exponential  # Automatic retry with backoff


# Read OPENAI_API_KEY etc. from .env; override=True lets .env win over existing env vars
load_dotenv(override=True)

# LLM used to do the chunking (small and cheap model is enough for this task)
MODEL = "openai/gpt-4.1-mini"

# Where the vector DB is stored on disk (one folder up from this file)
DB_NAME = str(Path(__file__).parent.parent / "preprocessed_db")
# Name of the Chroma collection (like a table) that holds the chunks
collection_name = "docs"
# OpenAI model that turns text into vectors
embedding_model = "text-embedding-3-large"
# Root folder of the source documents; each subfolder is a document "type"
KNOWLEDGE_BASE_PATH = Path(__file__).parent.parent / "knowledge-base"
# Rough characters-per-chunk target, used to suggest a minimum chunk count to the LLM
AVERAGE_CHUNK_SIZE = 100
# Retry policy: wait 1s * 2^n between attempts, but never less than 10s or more than 240s.
# The long minimum helps ride out rate-limit errors.
wait = wait_exponential(multiplier=1, min=10, max=240)


# Number of parallel worker processes for chunking
WORKERS = 3

# OpenAI client (reads the API key from the environment)
openai = OpenAI()


class Result(BaseModel):
    """A final chunk ready to be stored: the text to embed plus its metadata."""

    page_content: str
    metadata: dict


class Chunk(BaseModel):
    """One chunk as returned by the LLM. The Field descriptions are sent to the
    model as part of the JSON schema, so they act as instructions for each field."""

    headline: str = Field(
        description="A brief heading for this chunk, typically a few words, that is most likely to be surfaced in a query",
    )
    summary: str = Field(
        description="A few sentences summarizing the content of this chunk to answer common questions"
    )
    original_text: str = Field(
        description="The original text of this chunk from the provided document, exactly as is, not changed in any way"
    )

    def as_result(self, document):
        # Keep track of where the chunk came from so answers can cite sources
        metadata = {"source": document["source"], "type": document["type"]}
        return Result(
            # Embed headline + summary + original text together: the headline and
            # summary add query-friendly wording that improves retrieval
            page_content=self.headline + "\n\n" + self.summary + "\n\n" + self.original_text,
            metadata=metadata,
        )


class Chunks(BaseModel):
    """Wrapper so the LLM's structured output is a list of Chunk objects."""

    chunks: list[Chunk]


def fetch_documents():
    """A homemade version of the LangChain DirectoryLoader"""

    documents = []

    # Each top-level folder in the knowledge base is a category (e.g. employees, products)
    for folder in KNOWLEDGE_BASE_PATH.iterdir():
        doc_type = folder.name
        # rglob searches recursively for every markdown file in that folder
        for file in folder.rglob("*.md"):
            with open(file, "r", encoding="utf-8") as f:
                # Store the full text along with its category and file path
                documents.append({"type": doc_type, "source": file.as_posix(), "text": f.read()})

    print(f"Loaded {len(documents)} documents")
    return documents


def make_prompt(document):
    # Suggest a minimum number of chunks based on document length
    how_many = (len(document["text"]) // AVERAGE_CHUNK_SIZE) + 1
    # The prompt tells the LLM to cover the whole document, overlap chunks by ~25%,
    # and return a headline, summary and verbatim text for each chunk
    return f"""
You take a document and you split the document into overlapping chunks for a KnowledgeBase.

The document is from the shared drive of a company called Insurellm.
The document is of type: {document["type"]}
The document has been retrieved from: {document["source"]}

A chatbot will use these chunks to answer questions about the company.
You should divide up the document as you see fit, being sure that the entire document is returned across the chunks - don't leave anything out.
This document should probably be split into at least {how_many} chunks, but you can have more or less as appropriate, ensuring that there are individual chunks to answer specific questions.
There should be overlap between the chunks as appropriate; typically about 25% overlap or about 50 words, so you have the same text in multiple chunks for best retrieval results.

For each chunk, you should provide a headline, a summary, and the original text of the chunk.
Together your chunks should represent the entire document with overlap.

Here is the document:

{document["text"]}

Respond with the chunks.
"""


def make_messages(document):
    # Chat format expected by the LLM API: a single user message holding the prompt
    return [
        {"role": "user", "content": make_prompt(document)},
    ]


# If this function raises (rate limit, bad JSON, network), retry using the backoff policy above.
# Note: no stop condition is set, so it retries forever.
@retry(wait=wait)
def process_document(document):
    """Send one document to the LLM and return its chunks as Result objects."""
    messages = make_messages(document)
    # response_format=Chunks forces the model to reply with JSON matching the Chunks schema
    response = completion(model=MODEL, messages=messages, response_format=Chunks)
    # The reply is a JSON string
    reply = response.choices[0].message.content
    # Parse and validate it into Chunk objects (raises if malformed, which triggers a retry)
    doc_as_chunks = Chunks.model_validate_json(reply).chunks
    # Convert each Chunk into a storable Result with source metadata
    return [chunk.as_result(document) for chunk in doc_as_chunks]


def create_chunks(documents):
    """
    Create chunks using a number of workers in parallel.
    If you get a rate limit error, set the WORKERS to 1.
    """
    chunks = []
    # A pool of worker processes; LLM calls are slow, so running them in parallel saves time
    with Pool(processes=WORKERS) as pool:
        # imap_unordered yields each document's result as soon as it finishes (order doesn't matter);
        # tqdm shows progress, and total is needed because the iterator has no length
        for result in tqdm(pool.imap_unordered(process_document, documents), total=len(documents)):
            # Each result is a list of chunks for one document; flatten into one big list
            chunks.extend(result)
    return chunks


def create_embeddings(chunks):
    """Embed every chunk and save the vectors in Chroma, replacing any previous index."""
    # Open (or create) the on-disk vector database
    chroma = PersistentClient(path=DB_NAME)
    # Drop the old collection so re-running doesn't create duplicates
    if collection_name in [c.name for c in chroma.list_collections()]:
        chroma.delete_collection(collection_name)
    # Cached answers were based on the old knowledge base, so drop them too
    if "answer_cache" in [c.name for c in chroma.list_collections()]:
        chroma.delete_collection("answer_cache")

    # Text to embed for each chunk
    texts = [chunk.page_content for chunk in chunks]
    # One API call embeds all texts (may hit input size limits for very large chunk counts)
    emb = openai.embeddings.create(model=embedding_model, input=texts).data
    # Pull out the raw float vectors, in the same order as texts
    vectors = [e.embedding for e in emb]

    # Create the fresh, empty collection
    collection = chroma.get_or_create_collection(collection_name)

    # Chroma needs a unique string id per record; use the index
    ids = [str(i) for i in range(len(chunks))]
    # Metadata (source, type) stored alongside each vector
    metas = [chunk.metadata for chunk in chunks]

    # Store vectors, original text and metadata together
    collection.add(ids=ids, embeddings=vectors, documents=texts, metadatas=metas)
    print(f"Vectorstore created with {collection.count()} documents")


# The guard is required with multiprocessing: worker processes re-import this module,
# and without it they would each re-run the whole pipeline
if __name__ == "__main__":
    documents = fetch_documents()  # 1. Load the markdown files
    chunks = create_chunks(documents)  # 2. LLM-based chunking, in parallel
    create_embeddings(chunks)  # 3. Embed and store in Chroma
    print("Ingestion complete")
