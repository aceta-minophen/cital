"""State definitions for LangGraph"""
from typing import Annotated, Sequence
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from utils.reducers import messages_reducer

class ChatState(TypedDict):
    """State structure for the chatbot graph"""
    messages: Annotated[Sequence[BaseMessage], messages_reducer]
    summary: str
    retrieved_context: str
