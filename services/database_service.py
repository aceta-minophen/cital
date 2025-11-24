"""Database service for employee leave data"""
from typing import Optional, Dict
import sqlite3
import os
from config import settings

class DatabaseService:
    """Manages employee leave database operations"""
    
    def __init__(self, db_path: str = "./employee_leaves.db"):
        self.db_path = db_path
        self._initialize_database()
    
    def _initialize_database(self):
        """Initialize database with sample data"""
        # Create database if it doesn't exist
        if not os.path.exists(self.db_path):
            print(f"[Creating employee leave database: {self.db_path}]")
            self._create_tables()
            self._populate_sample_data()
        else:
            print(f"[Connected to existing database: {self.db_path}]")
    
    def _create_tables(self):
        """Create database tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Employee table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS employees (
                employee_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL,
                department TEXT,
                join_date TEXT
            )
        """)
        
        # Leave balance table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS leave_balance (
                employee_id TEXT PRIMARY KEY,
                sick_leave_total INTEGER,
                sick_leave_used INTEGER,
                casual_leave_total INTEGER,
                casual_leave_used INTEGER,
                earned_leave_total INTEGER,
                earned_leave_used INTEGER,
                year INTEGER,
                FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
            )
        """)
        
        # Leave history table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS leave_history (
                leave_id INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_id TEXT,
                leave_type TEXT,
                start_date TEXT,
                end_date TEXT,
                days INTEGER,
                status TEXT,
                reason TEXT,
                FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
            )
        """)
        
        conn.commit()
        conn.close()
        print("[Database tables created]")
    
    def _populate_sample_data(self):
        """Populate with sample employee data"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Sample employees
        employees = [
            ("EMP001", "John Doe", "john.doe@company.com", "Engineering", "2022-01-15"),
            ("EMP002", "Jane Smith", "jane.smith@company.com", "HR", "2021-06-20"),
            ("EMP003", "Bob Johnson", "bob.johnson@company.com", "Marketing", "2023-03-10"),
        ]
        
        cursor.executemany(
            "INSERT INTO employees VALUES (?, ?, ?, ?, ?)",
            employees
        )
        
        # Sample leave balances
        balances = [
            ("EMP001", 10, 3, 12, 5, 20, 8, 2025),  # John has used some leaves
            ("EMP002", 10, 1, 12, 2, 20, 10, 2025),
            ("EMP003", 10, 0, 12, 0, 20, 0, 2025),  # Bob hasn't used any
        ]
        
        cursor.executemany(
            "INSERT INTO leave_balance VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            balances
        )
        
        # Sample leave history
        history = [
            ("EMP001", "Sick Leave", "2025-09-05", "2025-09-07", 3, "Approved", "Flu"),
            ("EMP001", "Casual Leave", "2025-10-10", "2025-10-14", 5, "Approved", "Personal"),
            ("EMP001", "Earned Leave", "2025-08-01", "2025-08-08", 8, "Approved", "Vacation"),
            ("EMP002", "Sick Leave", "2025-11-01", "2025-11-01", 1, "Approved", "Doctor visit"),
            ("EMP002", "Casual Leave", "2025-07-15", "2025-07-16", 2, "Approved", "Family event"),
        ]
        
        cursor.executemany(
            "INSERT INTO leave_history (employee_id, leave_type, start_date, end_date, days, status, reason) VALUES (?, ?, ?, ?, ?, ?, ?)",
            history
        )
        
        conn.commit()
        conn.close()
        print("[Sample data populated]")
    
    def get_employee_by_id(self, employee_id: str) -> Optional[Dict]:
        """Get employee details by ID"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute(
            "SELECT * FROM employees WHERE employee_id = ?",
            (employee_id,)
        )
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return dict(row)
        return None
    
    def get_leave_balance(self, employee_id: str) -> Optional[Dict]:
        """Get leave balance for an employee"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute(
            "SELECT * FROM leave_balance WHERE employee_id = ?",
            (employee_id,)
        )
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            data = dict(row)
            # Calculate remaining leaves
            data['sick_leave_remaining'] = data['sick_leave_total'] - data['sick_leave_used']
            data['casual_leave_remaining'] = data['casual_leave_total'] - data['casual_leave_used']
            data['earned_leave_remaining'] = data['earned_leave_total'] - data['earned_leave_used']
            return data
        return None
    
    def get_leave_history(self, employee_id: str, limit: int = 10) -> list:
        """Get leave history for an employee"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute(
            """
            SELECT * FROM leave_history 
            WHERE employee_id = ? 
            ORDER BY start_date DESC 
            LIMIT ?
            """,
            (employee_id, limit)
        )
        
        rows = cursor.fetchall()
        conn.close()
        
        return [dict(row) for row in rows]
    
    def search_employee_by_name(self, name: str) -> list:
        """Search employees by name (partial match)"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute(
            "SELECT * FROM employees WHERE name LIKE ?",
            (f"%{name}%",)
        )
        
        rows = cursor.fetchall()
        conn.close()
        
        return [dict(row) for row in rows]
