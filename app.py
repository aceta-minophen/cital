import time
import uuid

import streamlit as st

from graph import ChatWorkflow  # adjust import path if needed


# ---------- Helpers ---------- #

def init_workflow():
    """Initialize ChatWorkflow & graph only once per user session."""
    if "workflow" not in st.session_state:
        st.session_state.workflow = ChatWorkflow()
        st.session_state.app = st.session_state.workflow.get_app()
        # Unique thread per browser session (important for checkpointer)
        st.session_state.thread_id = f"web-{uuid.uuid4()}"
    if "messages" not in st.session_state:
        st.session_state.messages = []  # [{role, content}, ...]


def extract_assistant_text(messages):
    """Get the last assistant message content from a messages list."""
    if not messages:
        return ""
    last = messages[-1]
    if isinstance(last, dict) and "content" in last:
        return last["content"]
    if hasattr(last, "content"):
        return last.content
    return str(last)


def stream_text(text: str, delay: float = 0.02):
    """Stream text word by word (fake streaming like your example)."""
    for word in text.split():
        yield word + " "
        time.sleep(delay)


# ---------- UI ---------- #

st.set_page_config(page_title="HR Leave Assistant", page_icon="📝")
st.title("📝 HR Leave Assistant")

st.write(
    "Ask about your leave balances, eligibility, and company leave policies. "
    "Backed by LangGraph + Ollama + Chroma + SQLite."
)

# Sidebar: settings
with st.sidebar:
    st.header("Settings")

    # Employee ID (for personalized answers)
    employee_id = st.text_input(
        "Employee ID",
        value=st.session_state.get("employee_id", "EMP001"),
        help="Used to fetch your leave balance and history.",
    )
    st.session_state.employee_id = employee_id

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.experimental_rerun()

# Initialize workflow & session state
init_workflow()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
user_input = st.chat_input("Ask about your leaves or policies...")

if user_input:
    # 1) Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2) Run LangGraph workflow
    workflow = st.session_state.workflow
    app = st.session_state.app
    thread_id = st.session_state.thread_id

    # Build state for this turn
    state = {
        "messages": st.session_state.messages,
    }
    if employee_id:
        state["employee_id"] = employee_id

    try:
        result_state = app.invoke(
            state,
            config={"configurable": {"thread_id": thread_id}},
        )
    except Exception as e:
        with st.chat_message("assistant"):
            st.error(f"Something went wrong while running the assistant: {e}")
    else:
        # 3) Update messages from graph output
        st.session_state.messages = result_state.get("messages", st.session_state.messages)
        assistant_text = extract_assistant_text(st.session_state.messages) or "[No response generated]"

        # 4) Display assistant response with streaming effect
        with st.chat_message("assistant"):
            streamed = st.write_stream(stream_text(assistant_text))

        # (Optional) debug info
        intent = result_state.get("intent")
        needs_policy_lookup = result_state.get("needs_policy_lookup")
        needs_employee_lookup = result_state.get("needs_employee_lookup")
        routing_reasoning = result_state.get("routing_reasoning")

        # Uncomment to show debug info in UI:
        # with st.expander("Debug routing info"):
        #     st.write("Intent:", intent)
        #     st.write("needs_policy_lookup:", needs_policy_lookup)
        #     st.write("needs_employee_lookup:", needs_employee_lookup)
        #     st.write("routing_reasoning:", routing_reasoning)
