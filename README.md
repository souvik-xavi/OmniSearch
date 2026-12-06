# Insurellm Assistant

A RAG (retrieval-augmented generation) chat app that answers questions about Insurellm's
products, employees and contracts, using the markdown files in `knowledge-base/`.

- **Ingestion:** an LLM splits each document into chunks, which are embedded and stored in a local Chroma database.
- **Retrieval:** hybrid search (vector + BM25 keyword), merged with reciprocal rank fusion, then reranked by an LLM.
- **UI:** a ChatGPT-style chat built with Gradio. Sources appear under each answer.

## Requirements

- [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 and all dependencies for you)
- An OpenAI API key

## Quick start

```bash
# 1. Install dependencies (creates .venv)
uv sync

# 2. Add your API key
echo "OPENAI_API_KEY=sk-..." > .env

# 3. Build the vector database (one time, see note below)
uv run python -m implementation.ingest

# 4. Start the app
uv run python app.py
```

The app opens in your browser at <http://127.0.0.1:7860>.

> **Step 3 calls the OpenAI API** (chunking and embeddings for every document), so it takes
> a few minutes and costs a small amount. Run it once. It writes the `preprocessed_db/`
> folder, which the app reads. Re-run it only when you change the files in `knowledge-base/`.

## Project layout

```
app.py                  Gradio chat UI
implementation/
  ingest.py             Builds preprocessed_db/ from knowledge-base/
  answer.py             Hybrid search, rerank and answer generation
knowledge-base/         Source documents (company, contracts, employees, products)
preprocessed_db/        Chroma database (generated, git-ignored)
pyproject.toml, uv.lock Dependencies
```

## Configuration

Settings live at the top of `implementation/answer.py` and `implementation/ingest.py`:

| Setting | Where | Meaning |
|---|---|---|
| `MODEL` | both | Chat model used by LiteLLM, currently `openai/gpt-4.1-mini` |
| `embedding_model` | both | Embedding model, currently `text-embedding-3-large` |
| `RETRIEVAL_K` | answer.py | Candidates fetched per query before reranking |
| `FINAL_K` | answer.py | Chunks passed to the model as context |

To use another provider, change `MODEL` (for example `groq/...`) and add its key to `.env`,
such as `GROQ_API_KEY`. Embeddings still use OpenAI.

## Troubleshooting

- **App says "couldn't answer after 2 attempts":** the real error is printed in the terminal
  as `answer_question failed: ...`. The usual causes are a missing or invalid API key
  or no database yet (run step 3).
- **Answers are empty or irrelevant:** check that `preprocessed_db/` exists and was built
  from the current `knowledge-base/`.
- **Changed the knowledge base or models:** re-run ingestion, then restart the app. The keyword
  index is built once at startup.
- **Embedding model mismatch:** if you change `embedding_model`, delete `preprocessed_db/`
  and re-run ingestion, because old and new vectors are not compatible.
