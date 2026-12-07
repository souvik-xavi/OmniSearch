# Insurellm Assistant

A RAG (retrieval-augmented generation) chat app that answers questions about Insurellm's
products, employees and contracts, using the markdown files in `knowledge-base/`.

- **Ingestion:** an LLM splits each document into chunks, which are embedded and stored in a local Chroma database.
- **Retrieval:** hybrid search (vector + BM25 keyword), merged with reciprocal rank fusion, then reranked by an LLM.
- **UI:** a ChatGPT-style chat built with Gradio. Sources appear under each answer.
- **Sessions:** every conversation is saved to a local SQLite database and listed in the left panel. Long conversations are compacted automatically (see below).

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
  sessions.py           SQLite storage for sessions and messages
  memory.py             Token counting, compaction (summaries) and session titles
tests/                  Unit tests (uv run pytest)
knowledge-base/         Source documents (company, contracts, employees, products)
preprocessed_db/        Chroma database (generated, git-ignored)
sessions.db             Chat history (generated, git-ignored)
pyproject.toml, uv.lock Dependencies
```

## Session history

- Each conversation is stored in `sessions.db`. The app opens on the welcome screen with your past
  sessions listed in the left panel. Click one to load its messages, or use New chat / the ✕ to delete.
- **Title:** generated once, after the first answer of a session.
- **Compaction:** the model never gets more than 50,000 tokens in one prompt (system prompt +
  summary + history + retrieved chunks + question). When a prompt would be larger, the oldest turns are
  folded into a rolling summary until it fits under 35,000. The full transcript stays visible and
  stored; only what the model sees is shortened.
- Thresholds are at the top of `implementation/memory.py` (`MAX_PROMPT_TOKENS`, `TARGET_PROMPT_TOKENS`).
- To wipe all history, stop the app and delete `sessions.db*`.

## Configuration

Settings live at the top of `implementation/answer.py` and `implementation/ingest.py`:

| Setting | Where | Meaning |
|---|---|---|
| `MODEL` | both | Chat model used by LiteLLM, currently `openai/gpt-4.1-mini` |
| `embedding_model` | both | Embedding model, currently `text-embedding-3-large` |
| `RETRIEVAL_K` | answer.py | Candidates fetched per query before reranking |
| `FINAL_K` | answer.py | Chunks passed to the model as context |
| `SUMMARY_MODEL`, `TITLE_MODEL` | memory.py | Models for compaction summaries and titles |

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
