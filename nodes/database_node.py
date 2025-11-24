"""Database node for querying employee leave information"""
from models import ChatState
from langchain_core.messages import HumanMessage
import re

class DatabaseNode:
    """Handles database queries for employee leave information"""
    
    def __init__(self, database_service):
        self.db = database_service
        # For this example, we'll use a default employee ID
        # In production, you'd get this from authentication/session
        self.current_employee_id = "EMP001"  # John Doe
    
    def __call__(self, state: ChatState) -> dict:
        """
        Check if query needs database lookup and fetch data
        
        Args:
            state: Current chat state
            
        Returns:
            Updated state with database context
        """
        messages = state["messages"]
        
        # Get the latest user message
        user_messages = [m for m in messages if isinstance(m, HumanMessage)]
        if not user_messages:
            return {}
        
        query = user_messages[-1].content.lower()
        
        # Check if query is about personal leave data
        if self._is_personal_leave_query(query):
            db_context = self._fetch_leave_data(self.current_employee_id)
            
            if db_context:
                print(f"[Fetched leave data for employee {self.current_employee_id}]")
                return {"retrieved_context": db_context}
        
        # If not a personal query, return empty (will proceed to document retrieval)
        return {}
    
    def _is_personal_leave_query(self, query: str) -> bool:
        """Determine if query is about personal leave information"""
        personal_keywords = [
            "my leave", "my sick leave", "my casual leave", "my earned leave",
            "how many leaves do i have", "my remaining leave", "my leave balance",
            "leaves left", "how much leave", "my vacation",
            "leave i have taken", "my leave history", "leaves i used"
        ]
        
        return any(keyword in query for keyword in personal_keywords)
    
    def _fetch_leave_data(self, employee_id: str) -> str:
        """Fetch and format leave data from database"""
        try:
            # Get employee info
            employee = self.db.get_employee_by_id(employee_id)
            
            # Get leave balance
            balance = self.db.get_leave_balance(employee_id)
            
            # Get leave history
            history = self.db.get_leave_history(employee_id, limit=5)
            
            if not employee or not balance:
                return ""
            
            # Format the data
            context_parts = []
            
            # Employee info
            context_parts.append(f"=== Employee Information ===")
            context_parts.append(f"Name: {employee['name']}")
            context_parts.append(f"Employee ID: {employee['employee_id']}")
            context_parts.append(f"Department: {employee['department']}")
            context_parts.append(f"Join Date: {employee['join_date']}")
            context_parts.append("")
            
            # Leave balance
            context_parts.append(f"=== Leave Balance for {balance['year']} ===")
            context_parts.append(f"\nSick Leave:")
            context_parts.append(f"  Total: {balance['sick_leave_total']} days")
            context_parts.append(f"  Used: {balance['sick_leave_used']} days")
            context_parts.append(f"  Remaining: {balance['sick_leave_remaining']} days")
            
            context_parts.append(f"\nCasual Leave:")
            context_parts.append(f"  Total: {balance['casual_leave_total']} days")
            context_parts.append(f"  Used: {balance['casual_leave_used']} days")
            context_parts.append(f"  Remaining: {balance['casual_leave_remaining']} days")
            
            context_parts.append(f"\nEarned Leave:")
            context_parts.append(f"  Total: {balance['earned_leave_total']} days")
            context_parts.append(f"  Used: {balance['earned_leave_used']} days")
            context_parts.append(f"  Remaining: {balance['earned_leave_remaining']} days")
            context_parts.append("")
            
            # Recent leave history
            if history:
                context_parts.append(f"=== Recent Leave History ===")
                for leave in history:
                    context_parts.append(
                        f"- {leave['leave_type']}: {leave['start_date']} to {leave['end_date']} "
                        f"({leave['days']} days) - {leave['status']}"
                    )
                    if leave['reason']:
                        context_parts.append(f"  Reason: {leave['reason']}")
            
            return "\n".join(context_parts)
            
        except Exception as e:
            print(f"[Database query error: {e}]")
            return ""
