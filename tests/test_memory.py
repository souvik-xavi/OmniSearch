import pytest

from implementation import memory, sessions


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(sessions, "DB_PATH", tmp_path / "test.db")
    sessions.init_db()


def add_turn(sid, n, words=100):
    text = " ".join(["word"] * words)
    sessions.add_message(sid, "user", f"question {n} {text}", token_count=words)
    sessions.add_message(sid, "assistant", f"answer {n} {text}", token_count=words)


def fake_summarizer(old, messages):
    return f"{old}|folded {len(messages)}".strip("|")


def test_session_roundtrip_and_delete():
    sid = sessions.create_session("hello")
    sessions.add_message(sid, "user", "hi")
    sessions.add_message(sid, "assistant", "yo", sources=[{"name": "a", "type": "x"}])
    msgs = sessions.get_messages(sid)
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["sources"] == [{"name": "a", "type": "x"}]
    assert sessions.list_sessions()[0]["id"] == sid
    sessions.delete_session(sid)
    assert sessions.get_session(sid) is None
    assert sessions.get_messages(sid) == []  # messages cascade


def test_llm_view_skips_errors_and_unanswered():
    sid = sessions.create_session()
    add_turn(sid, 1)
    sessions.add_message(sid, "user", "failed question")
    sessions.add_message(sid, "assistant", "sorry", is_error=True)
    add_turn(sid, 2)
    history, summary = memory.llm_view(sid)
    assert [m["content"].split()[1] for m in history] == ["1", "1", "2", "2"]
    assert summary == ""


def test_compact_folds_oldest_turns_and_keeps_transcript(monkeypatch):
    monkeypatch.setattr(memory, "TARGET_PROMPT_TOKENS", 2_600)
    monkeypatch.setattr(memory, "SUMMARY_MAX_TOKENS", 100)
    monkeypatch.setattr(memory, "MIN_HISTORY_BUDGET", 0)
    sid = sessions.create_session()
    for n in range(1, 7):  # 6 turns x 200 tokens = 1200
        add_turn(sid, n)
    # budget = 2600 - 1900 - 100 = 600 tokens -> fold 3 turns, keep 3
    history, summary = memory.compact(sid, fixed_tokens=1_900, summarizer=fake_summarizer)
    assert len(history) == 6 and history[0]["content"].startswith("question 4")
    assert summary == "folded 6"
    # persisted: next view uses summary + remaining turns; full transcript still stored
    history2, summary2 = memory.llm_view(sid)
    assert history2 == history and summary2 == summary
    assert len(sessions.get_messages(sid)) == 12


def test_compact_is_rolling_and_keeps_minimum_turns(monkeypatch):
    monkeypatch.setattr(memory, "TARGET_PROMPT_TOKENS", 10)
    monkeypatch.setattr(memory, "MIN_HISTORY_BUDGET", 0)
    sid = sessions.create_session()
    for n in range(1, 5):
        add_turn(sid, n)
    memory.compact(sid, fixed_tokens=0, summarizer=fake_summarizer)
    history, summary = memory.compact(sid, fixed_tokens=0, summarizer=fake_summarizer)
    assert len(history) == memory.MIN_KEEP_TURNS * 2  # never folds the latest turns
    assert summary == "folded 4"  # 2nd call had nothing left to fold


def test_compact_nothing_to_fold_when_under_budget():
    sid = sessions.create_session()
    add_turn(sid, 1)
    history, summary = memory.compact(sid, fixed_tokens=0, summarizer=fake_summarizer)
    assert len(history) == 2 and summary == ""


def test_compact_failure_trims_without_saving(monkeypatch):
    monkeypatch.setattr(memory, "TARGET_PROMPT_TOKENS", 10)
    monkeypatch.setattr(memory, "MIN_HISTORY_BUDGET", 0)
    sid = sessions.create_session()
    for n in range(1, 5):
        add_turn(sid, n)

    def boom(old, messages):
        raise RuntimeError("llm down")

    history, summary = memory.compact(sid, fixed_tokens=0, summarizer=boom)
    assert len(history) == memory.MIN_KEEP_TURNS * 2 and summary == ""
    assert len(memory.llm_view(sid)[0]) == 8  # nothing persisted; retried next turn


def test_provisional_title():
    assert memory.provisional_title("   ") == "New chat"
    assert memory.provisional_title("Who is Alex Thomson?") == "Who is Alex Thomson?"
    long = memory.provisional_title("Tell me everything about the Carllm product line please")
    assert len(long) <= 41 and long.endswith("…")
