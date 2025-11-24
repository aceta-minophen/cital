"""Main entry point for the chatbot"""
import os
from config import settings
from graph import ChatWorkflow
from langchain_core.messages import HumanMessage

# Set environment
os.environ["LANGCHAIN_TRACING_V2"] = settings.LANGCHAIN_TRACING

def display_state_info(state: dict):
    """Display current state information"""
    messages = state.get("messages", [])
    summary = state.get("summary", "")
    context = state.get("retrieved_context", "")
    
    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
    
    system_count = sum(1 for m in messages if isinstance(m, SystemMessage))
    human_count = sum(1 for m in messages if isinstance(m, HumanMessage))
    ai_count = sum(1 for m in messages if isinstance(m, AIMessage))
    
    print(f"\n{'='*60}")
    print(f"[State Info]")
    print(f"Total messages: {len(messages)}")
    print(f"  - System: {system_count}, Human: {human_count}, AI: {ai_count}")
    print(f"Summary: {'Yes' if summary else 'No'} ({len(summary)} chars)" if summary else "Summary: No")
    print(f"Context: {'Yes' if context else 'No'} ({len(context)} chars)" if context else "Context: No")
    print(f"{'='*60}\n")

def main():
    """Main chat loop"""
    print("="*60)
    print("LangGraph RAG Chatbot - Leave Policy Assistant")
    print("="*60)
    print("Using ChromaDB vector store (local, persistent)")
    print("="*60)
    
    # Initialize workflow
    try:
        workflow = ChatWorkflow()
        app = workflow.get_app()
    except Exception as e:
        print(f"\n[CRITICAL ERROR: {e}]")
        import traceback
        print(traceback.format_exc())
        return
    
    config = {"configurable": {"thread_id": settings.DEFAULT_THREAD_ID}}
    
    # Show ChromaDB stats
    stats = workflow.vector_store_service.get_collection_stats()
    if stats:
        print(f"[ChromaDB Collection: {stats['name']}]")
        print(f"[Documents in collection: {stats['count']}]")
    
    print("="*60)
    print(f"Config: Summarize after {settings.SUMMARIZATION_THRESHOLD} messages")
    print(f"Config: Keep {settings.KEEP_RECENT_MESSAGES} recent messages")
    print(f"Config: Retrieve top {settings.TOP_K_RETRIEVAL} documents")
    print("="*60)
    print("\nCommands:")
    print("  'exit' or 'quit' - End conversation")
    print("  'state' - View current state")
    print("  'summary' - View conversation summary")
    print("  'stats' - View ChromaDB statistics")
    print("  'reset' - Delete and rebuild vector store")
    print("-"*60)
    
    while True:
        user_input = input("\nYou: ").strip()
        
        if user_input.lower() in ["exit", "quit"]:
            print("\nGoodbye! 👋")
            # Close connections before exiting
            workflow.vector_store_service._close_connections()
            break
        
        if user_input.lower() == "reset":
            try:
                print("\n[Resetting ChromaDB vector store...]")
                workflow.reset_vector_store()  # Use workflow method
                print("[Vector store reset complete!]")
                
                # Update stats
                stats = workflow.vector_store_service.get_collection_stats()
                if stats:
                    print(f"[New collection has {stats['count']} documents]")
            except Exception as e:
                print(f"Error resetting: {e}")
                import traceback
                print(traceback.format_exc())
            continue
        
        if user_input.lower() == "stats":
            try:
                stats = workflow.vector_store_service.get_collection_stats()
                if stats:
                    print(f"\n[ChromaDB Statistics]")
                    print(f"Collection: {stats['name']}")
                    print(f"Documents: {stats['count']}")
                else:
                    print("[Could not retrieve stats]")
            except Exception as e:
                print(f"Error: {e}")
            continue
        
        if user_input.lower() == "state":
            try:
                current_state = app.get_state(config)
                display_state_info(current_state.values)
            except Exception as e:
                print(f"Error: {e}")
            continue
        
        if user_input.lower() == "summary":
            try:
                current_state = app.get_state(config)
                summary = current_state.values.get("summary", "")
                if summary:
                    print(f"\n{'='*60}")
                    print("[Conversation Summary]")
                    print(f"{'='*60}")
                    print(summary)
                    print(f"{'='*60}\n")
                else:
                    print("\n[No summary yet]\n")
            except Exception as e:
                print(f"Error: {e}")
            continue
        
        if not user_input:
            continue
        
        try:
            response = app.invoke(
                {"messages": [HumanMessage(content=user_input)]},
                config=config
            )
            
            last_message = response["messages"][-1]
            print(f"\nBot: {last_message.content}")
            
            message_count = len(response["messages"])
            has_summary = bool(response.get("summary"))
            status = f"[{message_count} msgs"
            if has_summary:
                status += ", summarized"
            status += "]"
            print(status)
            
        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            print(traceback.format_exc())

if __name__ == "__main__":
    main()
