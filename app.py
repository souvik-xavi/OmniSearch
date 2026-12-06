import time
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

from implementation.answer import answer_question

load_dotenv(override=True)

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
#app { max-width: 780px; margin: 0 auto; padding: 0 16px; gap: 0 !important; position: relative; }

#topbar { align-items: center; padding: 14px 0 10px; }
#topbar h1 { font-size: 1.05rem; font-weight: 600; margin: 0; }
#topbar p { margin: 0; }
#new-chat { max-width: 130px; margin-left: auto; border-radius: 10px; }

/* ---------- conversation ---------- */
#chatbot {
  border: none !important; box-shadow: none !important; background: transparent !important;
}
#chatbot .placeholder-content { opacity: 1; }
.welcome { text-align: center; padding-top: 6vh; }
.welcome h2 { font-size: 1.9rem; font-weight: 600; margin: 0 0 6px; }
.welcome p { opacity: .6; margin: 0; }

#chatbot button[aria-label="Clear"] { display: none !important; }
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


def llm_history(history):
    """Conversation as plain role/content pairs, without the UI-only 'Sources' messages."""
    return [
        {"role": m["role"], "content": as_text(m["content"])}
        for m in history
        if not m.get("metadata")
    ]


def sources_message(context):
    """A collapsible 'Sources' block shown under the answer, one line per source file."""
    grouped = {}
    for doc in context:
        source = doc.metadata.get("source", "unknown")
        grouped.setdefault(source, doc.metadata.get("type", ""))
    lines = [f"- **{Path(src).stem}** · {kind}" for src, kind in grouped.items()]
    return {
        "role": "assistant",
        "content": "\n".join(lines),
        "metadata": {"title": f"Sources ({len(grouped)})", "status": "done"},
    }


def stream_text(text, step=3, delay=0.012):
    """Yield the text a few words at a time, for a typing effect."""
    words = text.split(" ")
    for end in range(step, len(words) + step, step):
        yield " ".join(words[:end])
        time.sleep(delay)


def respond(message, history):
    message = (message or "").strip()
    if not message:
        yield gr.update(), history, gr.update()
        return

    prior = llm_history(history)
    history = history + [{"role": "user", "content": message}]
    chips_hidden = gr.update(visible=False)
    # Lock the textbox and hide the suggestions while the answer is generated
    yield (
        gr.update(value="", interactive=False),
        history + [{"role": "assistant", "content": "Thinking…"}],
        chips_hidden,
    )

    try:
        answer, context = answer_question(message, prior)
    except Exception as e:
        print(f"answer_question failed: {e!r}")
        history = history + [{"role": "assistant", "content": FAILURE_MESSAGE}]
        yield gr.update(interactive=True), history, chips_hidden
        return

    for partial in stream_text(answer):
        yield (
            gr.update(),
            history + [{"role": "assistant", "content": partial}],
            chips_hidden,
        )

    history = history + [{"role": "assistant", "content": answer}]
    if context:
        history.append(sources_message(context))
    yield gr.update(interactive=True), history, chips_hidden


def reset():
    return gr.update(value="", interactive=True), [], gr.update(visible=True)


def main():
    theme = gr.themes.Soft(
        primary_hue="slate",
        neutral_hue="slate",
        font=["Inter", "system-ui", "sans-serif"],
    )

    with gr.Blocks(title="Insurellm Assistant") as ui:
        with gr.Column(elem_id="app"):
            with gr.Row(elem_id="topbar"):
                gr.HTML("<h1>🏢 Insurellm Assistant</h1>")
                clear = gr.Button("New chat", elem_id="new-chat", size="sm", variant="secondary")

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
                gr.HTML("<div id='disclaimer'>Answers are generated from the Insurellm knowledge base and may contain mistakes.</div>")

        outputs = [message, chatbot, chips]
        message.submit(respond, [message, chatbot], outputs)
        for chip in chip_buttons:
            # Clicking a suggestion sends it as the question
            chip.click(lambda q: q, chip, message).then(respond, [message, chatbot], outputs)
        clear.click(reset, None, outputs)

    ui.launch(inbrowser=True, theme=theme, css=CSS)


if __name__ == "__main__":
    main()
