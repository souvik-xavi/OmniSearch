"""Conversation memory: token counting, what the model sees, compaction and session titles.

The UI always shows the full transcript. The model sees `summary + recent messages`.
When a prompt (system prompt + summary + history + retrieved chunks + question) would exceed
MAX_PROMPT_TOKENS, the oldest turns are folded into a rolling summary until the prompt fits
under TARGET_PROMPT_TOKENS. Nothing is deleted from the database.
"""

import re
import threading

import litellm
from litellm import completion

from . import sessions

TOKEN_MODEL = "openai/gpt-4.1-mini"  # only used to pick the tokenizer
SUMMARY_MODEL = "openai/gpt-4.1-mini"
TITLE_MODEL = "openai/gpt-4.1-mini"

MAX_PROMPT_TOKENS = 50_000  # compact when the full prompt would be larger than this
TARGET_PROMPT_TOKENS = 35_000  # compact down to this, so we don't recompact every turn
SUMMARY_MAX_TOKENS = 1_500
MIN_KEEP_TURNS = 2  # never fold the most recent turns
MIN_HISTORY_BUDGET = 2_000
TITLE_MAX_CHARS = 60

_compact_lock = threading.Lock()


# --------------------------------------------------------------------- tokens


def count_text(text):
    return litellm.token_counter(model=TOKEN_MODEL, text=text or "")


def count_messages(messages):
    return litellm.token_counter(model=TOKEN_MODEL, messages=messages)


# ------------------------------------------------------------ what the model sees


def _turns(messages):
    """Group stored messages into (user, assistant) turns the model should see.

    Skips compacted messages, error replies, and user messages that never got an answer.
    """
    active = [m for m in messages if not m["compacted"]]
    turns, i = [], 0
    while i < len(active) - 1:
        user, reply = active[i], active[i + 1]
        if user["role"] == "user" and reply["role"] == "assistant" and not reply["is_error"]:
            turns.append((user, reply))
            i += 2
        else:
            i += 1
    return turns


def _flatten(turns):
    history = []
    for user, reply in turns:
        history.append({"role": "user", "content": user["content"]})
        history.append({"role": "assistant", "content": reply["content"]})
    return history


def llm_view(session_id):
    """(history, summary) to send to the model for this session."""
    session = sessions.get_session(session_id)
    if not session:
        return [], ""
    return _flatten(_turns(sessions.get_messages(session_id))), session["summary"]


# ------------------------------------------------------------------ compaction


def summarize(old_summary, messages):
    """Fold messages into the rolling summary with the LLM."""
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
    prompt = f"""You maintain a running summary of a conversation between a user and an assistant for Insurellm.

Existing summary (may be empty):
{old_summary or "(none)"}

New messages to fold into the summary:
{transcript}

Write the updated summary. Keep names, numbers, dates, decisions, the user's goals and
preferences, and any open questions. Drop pleasantries and repetition.
Stay under {SUMMARY_MAX_TOKENS // 2} words. Reply with the summary only."""
    response = completion(
        model=SUMMARY_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=SUMMARY_MAX_TOKENS,
    )
    return response.choices[0].message.content.strip()


def compact(session_id, fixed_tokens, summarizer=summarize):
    """Fold the oldest turns into the summary until the prompt fits TARGET_PROMPT_TOKENS.

    `fixed_tokens` is the prompt size without any history (system prompt, chunks, question).
    Returns the new (history, summary). If the summarizer fails, returns a trimmed history
    without saving anything, so the answer still goes out and compaction retries next turn.
    """
    with _compact_lock:
        session = sessions.get_session(session_id)
        summary = session["summary"] if session else ""
        turns = _turns(sessions.get_messages(session_id))

        def tokens(turn):
            return sum(m["token_count"] or count_text(m["content"]) for m in turn)

        budget = max(TARGET_PROMPT_TOKENS - fixed_tokens - SUMMARY_MAX_TOKENS, MIN_HISTORY_BUDGET)
        remaining = sum(tokens(t) for t in turns)
        folded = 0
        while len(turns) - folded > MIN_KEEP_TURNS and remaining > budget:
            remaining -= tokens(turns[folded])
            folded += 1

        if folded == 0:
            return _flatten(turns), summary

        old, keep = turns[:folded], turns[folded:]
        old_messages = [m for turn in old for m in turn]
        try:
            new_summary = summarizer(summary, old_messages)
        except Exception as e:
            print(f"compaction failed, trimming history instead: {e!r}")
            return _flatten(keep), summary

        sessions.apply_compaction(session_id, new_summary, [m["id"] for m in old_messages])
        return _flatten(keep), new_summary


# ---------------------------------------------------------------------- titles


def provisional_title(text):
    """Shown immediately, until the generated title replaces it."""
    text = " ".join((text or "").split())
    if len(text) <= 40:
        return text or "New chat"
    return text[:40].rsplit(" ", 1)[0] + "…"


def generate_title(question, answer):
    """A short title (6 words or fewer) for the session, or None if the call fails."""
    prompt = f"""Write a short title (6 words or fewer) for this conversation.
Reply with the title only: no quotes, no trailing punctuation.

User: {question}
Assistant: {answer[:600]}"""
    try:
        response = completion(
            model=TITLE_MODEL, messages=[{"role": "user", "content": prompt}], max_tokens=24
        )
    except Exception as e:
        print(f"title generation failed: {e!r}")
        return None
    title = re.sub(r"^[\"'“”\s]+|[\"'“”.\s]+$", "", response.choices[0].message.content or "")
    return title[:TITLE_MAX_CHARS] or None
