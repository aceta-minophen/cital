"""Custom reducers for state management"""
from typing import Sequence
from langchain_core.messages import BaseMessage, SystemMessage

def messages_reducer(
    left: Sequence[BaseMessage], 
    right: Sequence[BaseMessage]
) -> list[BaseMessage]:
    """
    Custom reducer that allows both adding and replacing messages.
    
    If right starts with a SystemMessage containing a summary marker,
    it replaces the entire message history. Otherwise, it appends.
    """
    if not right:
        return list(left)
    
    # Check for summarization replacement
    if (right and 
        isinstance(right[0], SystemMessage) and 
        "Previous conversation summary:" in right[0].content):
        return list(right)
    
    # Normal append operation
    return list(left) + list(right)
