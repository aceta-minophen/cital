# main.py
import sys
from typing import Any, Dict, List

from graph import ChatWorkflow  # adjust if your path is different


def extract_assistant_text(messages: List[Any]) -> str:
    """
    Get the last assistant message content from a messages list.
    Works with dict-style messages or LangChain-style messages.
    """
    if not messages:
        return ""

    last = messages[-1]

    # Dict-style: {"role": "assistant", "content": "..."}
    if isinstance(last, dict) and "content" in last:
        return last["content"]

    # LangChain style (AIMessage)
    if hasattr(last, "content"):
        return last.content

    return str(last)


def main() -> None:
    # Initialize the workflow & graph
    print("🔧 Starting HR Leave Assistant (LangGraph)...")
    workflow = ChatWorkflow()
    app = workflow.get_app()

    print("\n✅ Assistant is ready.")
    print("Type 'exit', 'quit', or 'q' to leave.\n")

    # Ask for employee ID once (optional for generic policy Qs)
    employee_id = input(
        "Enter your employee ID (e.g. EMP001), or leave blank for generic questions: "
    ).strip()
    if employee_id:
        print(f"Using employee_id = {employee_id}")
    else:
        print("No employee_id provided – I will still answer general policy questions.\n")

    # Choose a thread_id for the checkpointer
    # For a CLI, one per process is fine; we can also key it by employee.
    thread_id = employee_id or "cli-session"

    messages: List[Dict[str, str]] = []

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 Exiting. Bye!")
            break

        if user_input.lower() in {"exit", "quit", "q"}:
            print("👋 Exiting. Bye!")
            break

        if not user_input:
            continue

        # Append user message to local history
        messages.append({"role": "user", "content": user_input})

        # Build state
        state: Dict[str, Any] = {
            "messages": messages,
        }
        if employee_id:
            state["employee_id"] = employee_id

        # Run the LangGraph app with a configurable thread_id
        try:
            result_state = app.invoke(
                state,
                config={"configurable": {"thread_id": thread_id}},
            )
        except Exception as e:
            print(f"\n[ERROR] Something went wrong while running the graph: {e}")
            continue

        # Update local messages
        messages = result_state.get("messages", messages)

        # Extract & print assistant reply
        assistant_text = extract_assistant_text(messages)
        if not assistant_text:
            assistant_text = "[No response generated]"

        print(f"\nAssistant: {assistant_text}")

        intent = result_state.get("intent")
        needs_policy_lookup = result_state.get("needs_policy_lookup")
        needs_employee_lookup = result_state.get("needs_employee_lookup")
        routing_reasoning = result_state.get("routing_reasoning")
        # Optional debug: routing info
        print("\n[Debug] intent:", intent)
        print("[Debug] needs_policy_lookup:", needs_policy_lookup)
        print("[Debug] needs_employee_lookup:", needs_employee_lookup)
        print("[Debug] routing_reasoning:", routing_reasoning)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[CRITICAL] Unhandled exception in main: {e}", file=sys.stderr)
        sys.exit(1)
