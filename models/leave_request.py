# models/leave_request.py
from typing import Literal, Optional
from datetime import date
from pydantic import BaseModel


class LeaveRequest(BaseModel):
    """
    Structured representation of a user's leave request,
    extracted from natural language by the LLM.
    """
    leave_type: Literal["sick", "casual", "earned", "unknown"]
    start_date: Optional[date] = None     # ISO date
    end_date: Optional[date] = None       # ISO date
    days_requested: Optional[int] = None  # If both days and dates are given, they should be consistent
    is_half_day: bool = False
    notes: Optional[str] = None

