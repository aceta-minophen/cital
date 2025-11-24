# quick_test_supervisor.py
from models.routing import LeaveQueryRouting
from services.llm_service import LLMService
from nodes.supervisor_node import SupervisorNode


class DummyNode:
    def __init__(self, name):
        self.name = name

    def __call__(self, state):
        state[f"{self.name}_called"] = True
        return state


if __name__ == "__main__":
    llm_service = LLMService()  # uses your local Ollama model
    db_node = DummyNode("db")
    retrieval_node = DummyNode("retrieval")
    summarization_node = DummyNode("summary")

    supervisor = SupervisorNode(
        llm_service,
        db_node,
        retrieval_node,
        summarization_node,
    )

    state = {
        "messages": [
            {"role": "user", "content": "How many sick leaves do I have left?"}
        ]
    }

    new_state = supervisor(state)
    print(new_state)
