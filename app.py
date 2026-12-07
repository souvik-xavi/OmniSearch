import os
import socket
import time
from datetime import datetime, timedelta
from pathlib import Path

def prefer_ipv4():
    """Try IPv4 addresses before IPv6.

    On networks where IPv6 is broken, Python waits for every IPv6 connection attempt to time
    out before falling back to IPv4, which makes each OpenAI call take many seconds.
    IPv6 stays available as a fallback.
    """
    original = socket.getaddrinfo

    def getaddrinfo(*args, **kwargs):
        results = original(*args, **kwargs)
        return sorted(results, key=lambda r: r[0] != socket.AF_INET)  # stable: IPv4 first

    socket.getaddrinfo = getaddrinfo


prefer_ipv4()

# This must run before the libraries below are imported, because they make network calls on import
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # use the bundled price list

import gradio as gr  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from implementation import memory, sessions  # noqa: E402
from implementation.answer import answer_question  # noqa: E402

load_dotenv(override=True)
sessions.init_db()



EXAMPLES = [
    "Who is Alex Thomson?",
    "What products does Insurellm offer?",
    "Which employees won an Innovation Award?",
    "Summarize Insurellm's contract terms.",
]

FAILURE_MESSAGE = "Sorry, I couldn't answer that after 2 attempts. Please try again."

CSS = """
/* ---------- page shell: one centered column, like ChatGPT ---------- */
.gradio-container { max-width: 100% !important; padding: 0 !important; }
footer { display: none !important; }
#shell { gap: 0 !important; align-items: stretch; flex-wrap: nowrap !important; }
#history {
  flex: 0 0 270px !important; min-width: 270px !important; max-width: 270px;
  height: 100vh; position: sticky; top: 0; overflow-y: auto; padding: 14px 10px !important;
  background: var(--background-fill-secondary); border-right: 1px solid var(--border-color-primary);
  gap: 2px !important;
}
#new-chat { width: 100%; max-width: none; margin: 0 0 10px; border-radius: 10px; font-weight: 600; }
.sess-group { font-size: .72rem; font-weight: 600; opacity: .55; padding: 12px 8px 4px; text-transform: uppercase; letter-spacing: .04em; }
.sess-empty { opacity: .55; font-size: .85rem; padding: 8px; }
.sess-row { gap: 2px !important; flex-wrap: nowrap !important; align-items: center; }
.sess-row .sess {
  text-align: left; justify-content: flex-start; background: transparent !important; border: none !important;
  box-shadow: none !important; font-weight: 400; border-radius: 10px; overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap; min-width: 0;
}
.sess-row .sess:hover { background: var(--background-fill-primary) !important; }
.sess-row .sess.active { background: var(--background-fill-primary) !important; font-weight: 600; }
.sess-row .sess-del {
  flex: 0 0 30px !important; min-width: 30px !important; padding: 0 !important; opacity: 0;
  background: transparent !important; border: none !important; box-shadow: none !important;
}
.sess-row:hover .sess-del { opacity: .6; }
.sess-row .sess-del:hover { opacity: 1; }
#main { min-width: 0; }
@media (max-width: 900px) { #history { display: none; } }

#app { max-width: 780px; margin: 0 auto; padding: 0 16px; gap: 0 !important; position: relative; }

#topbar { align-items: center; padding: 14px 0 10px; }
#topbar h1 { font-size: 1.05rem; font-weight: 600; margin: 0; }
#topbar p { margin: 0; }

/* ---------- conversation ---------- */
#chatbot {
  border: none !important; box-shadow: none !important; background: transparent !important;
}
#chatbot .placeholder-content { opacity: 1; }
.welcome { text-align: center; padding-top: 6vh; }
.welcome h2 { font-size: 1.9rem; font-weight: 600; margin: 0 0 6px; }
.welcome p { opacity: .6; margin: 0; }

#chatbot button[aria-label="Clear"] { display: none !important; }
/* Gradio's own typing dots render above the new question; we show "Thinking…" below it instead */
#chatbot .message.pending, #chatbot .message-row:has(.message.pending) { display: none !important; }
#chatbot .message-content, #chatbot .prose { font-size: .98rem; line-height: 1.65; }
#chatbot .message-buttons-right, #chatbot .message-buttons-left { opacity: .55; }
#chatbot .thought-group { border-radius: 12px; margin-top: 6px; }

/* assistant: plain text on the page; user: soft bubble on the right */
#chatbot .message.bot, #chatbot .bot .message-content, #chatbot .bot.message {
  background: transparent !important; border: none !important; box-shadow: none !important;
}
#chatbot .message.user, #chatbot .user .message-content, #chatbot .user.message {
  background: var(--background-fill-secondary) !important;
  border: none !important; border-radius: 22px !important;
}

/* ---------- suggestion cards ---------- */
/* overlaid on the chat area so hiding them never shifts the layout */
#chips {
  position: absolute; left: 16px; right: auto; width: calc(100% - 32px) !important; box-sizing: border-box; bottom: 175px; z-index: 4; margin: 0 !important; padding: 0 !important;
  gap: 10px; flex-wrap: wrap; justify-content: center; background: transparent;
}
#chips button {
  border-radius: 14px; font-size: .88rem; text-align: left; padding: 12px 14px;
  background: transparent; border: 1px solid var(--border-color-primary);
  min-width: 220px; flex: 1 1 calc(50% - 10px); max-width: calc(50% - 5px); font-weight: 500;
}
#chips button:hover { background: var(--background-fill-secondary); }

/* ---------- composer: rounded pill pinned to the bottom ---------- */
#composer {
  position: sticky; bottom: 0; z-index: 5; padding: 8px 0 6px;
  background: var(--background-fill-primary);
}
#msg {
  border: 1px solid var(--border-color-primary) !important; border-radius: 26px !important;
  box-shadow: 0 2px 10px rgba(0,0,0,.06); padding: 4px 8px 4px 6px !important;
  background: var(--background-fill-primary) !important;
}
#msg textarea { font-size: 1rem; padding: 12px 14px !important; background: transparent !important; }
#msg > *, #msg .container, #msg label { background: transparent !important; box-shadow: none !important; border: none !important; }
#msg button.submit-button, #msg .submit-button {
  border-radius: 999px !important; width: 36px; height: 36px; min-width: 36px;
  background: var(--body-text-color) !important; color: var(--background-fill-primary) !important;
}
#msg .submit-button svg { fill: currentColor; }
#disclaimer { text-align: center; font-size: .72rem; opacity: .55; padding: 2px 0 10px; }
"""

WELCOME = (
    "<div class='welcome'><h2>What can I help you with?</h2>"
    "<p>Ask about Insurellm's products, employees and contracts.</p></div>"
)


def as_text(content):
    """Gradio 6 may store message content as a list of blocks; flatten to a string."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text", "")
    if isinstance(content, list):
        return "".join(as_text(part) for part in content)
    return str(content)


def sources_from_context(context):
    """One entry per source file (for storing with the answer)."""
    grouped = {}
    for doc in context:
        source = doc.metadata.get("source", "unknown")
        grouped.setdefault(source, doc.metadata.get("type", ""))
    return [{"name": Path(src).stem, "type": kind} for src, kind in grouped.items()]


def sources_message(sources):
    """A collapsible 'Sources' block shown under the answer."""
    lines = [f"- **{s['name']}** · {s['type']}" for s in sources]
    return {
        "role": "assistant",
        "content": "\n".join(lines),
        "metadata": {"title": f"Sources ({len(sources)})", "status": "done"},
    }


def display_messages(session_id):
    """Rebuild the chat window for a stored session (full transcript, compacted or not)."""
    shown = []
    for m in sessions.get_messages(session_id):
        shown.append({"role": m["role"], "content": m["content"]})
        if m["sources"]:
            shown.append(sources_message(m["sources"]))
    return shown


def stream_text(text, step=3, delay=0.012):
    """Yield the text a few words at a time, for a typing effect."""
    words = text.split(" ")
    for end in range(step, len(words) + step, step):
        yield " ".join(words[:end])
        time.sleep(delay)


def respond(message, history, sid, version):
    message = (message or "").strip()
    if not message:
        yield gr.update(), history, gr.update(), sid, version
        return

    hide_chips = gr.update(visible=False)
    if not sessions.get_session(sid):
        sid = sessions.create_session(memory.provisional_title(message))
        version += 1

    # What the model sees (summary + recent turns), read before this message is stored
    prior, summary = memory.llm_view(sid)
    sessions.add_message(sid, "user", message, token_count=memory.count_text(message))
    history = history + [{"role": "user", "content": message}]
    # Lock the textbox and hide the suggestions while the answer is generated
    yield (
        gr.update(value="", interactive=False),
        history + [{"role": "assistant", "content": "Thinking…"}],
        hide_chips,
        sid,
        version,
    )

    try:
        answer, context = answer_question(
            message,
            prior,
            summary,
            compactor=lambda fixed_tokens: memory.compact(sid, fixed_tokens),
        )
    except Exception as e:
        print(f"answer_question failed: {e!r}")
        sessions.add_message(sid, "assistant", FAILURE_MESSAGE, is_error=True)
        history = history + [{"role": "assistant", "content": FAILURE_MESSAGE}]
        yield gr.update(interactive=True), history, hide_chips, sid, version
        return

    for partial in stream_text(answer):
        shown = history + [{"role": "assistant", "content": partial}]
        yield gr.update(), shown, hide_chips, sid, version

    sources = sources_from_context(context)
    sessions.add_message(
        sid, "assistant", answer, sources=sources, token_count=memory.count_text(answer)
    )
    history = history + [{"role": "assistant", "content": answer}]
    if sources:
        history.append(sources_message(sources))
    yield gr.update(interactive=True), history, hide_chips, sid, version

    # Title: generated once, after the first answer of the session. The answer is already
    # on screen, so this only delays the sidebar update.
    if not prior and not sessions.get_session(sid)["title_generated"]:
        title = memory.generate_title(message, answer) or sessions.get_session(sid)["title"]
        sessions.set_title(sid, title, generated=True)
        yield gr.update(), history, hide_chips, sid, version + 1


def open_session(sid):
    shown = display_messages(sid)
    return gr.update(value="", interactive=True), shown, gr.update(visible=not shown), sid


def delete_session(target, current, version):
    sessions.delete_session(target)
    if target == current:
        return gr.update(value="", interactive=True), [], gr.update(visible=True), None, version + 1
    return gr.update(), gr.update(), gr.update(), current, version + 1


def reset():
    return gr.update(value="", interactive=True), [], gr.update(visible=True), None


def group_label(updated_at):
    day = datetime.fromisoformat(updated_at).astimezone().date()
    today = datetime.now().astimezone().date()
    if day >= today:
        return "Today"
    if day == today - timedelta(days=1):
        return "Yesterday"
    if day > today - timedelta(days=8):
        return "Previous 7 days"
    return "Older"


def main():
    theme = gr.themes.Soft(
        primary_hue="slate",
        neutral_hue="slate",
        font=["Inter", "system-ui", "sans-serif"],
    )

    with gr.Blocks(title="Insurellm Assistant") as ui:
        sid = gr.State(None)  # the open session; a fresh page starts with none
        version = gr.State(0)  # bumped whenever the session list changes

        with gr.Row(elem_id="shell"):
            with gr.Column(elem_id="history"):
                new_chat = gr.Button("＋ New chat", elem_id="new-chat", variant="secondary")

                @gr.render(inputs=[sid, version])
                def session_list(current, _version):
                    items = sessions.list_sessions()
                    if not items:
                        gr.HTML("<div class='sess-empty'>No conversations yet</div>")
                        return
                    last_group = None
                    for item in items:
                        group = group_label(item["updated_at"])
                        if group != last_group:
                            gr.HTML(f"<div class='sess-group'>{group}</div>")
                            last_group = group
                        with gr.Row(elem_classes="sess-row"):
                            classes = ["sess", "active"] if item["id"] == current else ["sess"]
                            open_btn = gr.Button(item["title"], elem_classes=classes, size="sm")
                            del_btn = gr.Button("✕", elem_classes="sess-del", size="sm")

                        def make_open(target):
                            def _open():
                                return open_session(target)

                            return _open

                        def make_delete(target):
                            def _delete(current_sid, v):
                                return delete_session(target, current_sid, v)

                            return _delete

                        open_btn.click(
                            make_open(item["id"]), None, [message, chatbot, chips, sid]
                        )
                        del_btn.click(
                            make_delete(item["id"]),
                            [sid, version],
                            [message, chatbot, chips, sid, version],
                        )

            with gr.Column(elem_id="main"):
                with gr.Column(elem_id="app"):
                    with gr.Row(elem_id="topbar"):
                        gr.HTML("<h1>🏢 Insurellm Assistant</h1>")

                    chatbot = gr.Chatbot(
                        elem_id="chatbot",
                        height="calc(100vh - 235px)",
                        show_label=False,
                        buttons=["copy"],
                        placeholder=WELCOME,
                        group_consecutive_messages=True,
                    )

                    with gr.Row(elem_id="chips") as chips:
                        chip_buttons = [gr.Button(q, variant="secondary") for q in EXAMPLES]

                    with gr.Column(elem_id="composer"):
                        message = gr.Textbox(
                            elem_id="msg",
                            placeholder="Message Insurellm Assistant",
                            show_label=False,
                            container=False,
                            lines=1,
                            max_lines=6,
                            autofocus=True,
                            submit_btn=True,
                        )
                        gr.HTML(
                            "<div id='disclaimer'>Answers are generated from the Insurellm "
                            "knowledge base and may contain mistakes.</div>"
                        )

        outputs = [message, chatbot, chips, sid, version]
        message.submit(respond, [message, chatbot, sid, version], outputs)
        for chip in chip_buttons:
            # Clicking a suggestion sends it as the question
            chip.click(lambda q: q, chip, message).then(
                respond, [message, chatbot, sid, version], outputs
            )
        new_chat.click(reset, None, [message, chatbot, chips, sid])

    ui.launch(inbrowser=True, theme=theme, css=CSS)


if __name__ == "__main__":
    main()
