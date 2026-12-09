import sqlite3
import json
from datetime import datetime

DB_PATH = "satquery_audit.db"

def log_trace(result: dict):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS execution_traces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            query TEXT,
            selected_task TEXT,
            models_used TEXT,
            confidence REAL,
            full_json TEXT
        )
    """)
    trace = result.get("auditable_trace", {})
    conn.execute(
        "INSERT INTO execution_traces (timestamp, query, selected_task, models_used, confidence, full_json) VALUES (?, ?, ?, ?, ?, ?)",
        (
            datetime.utcnow().isoformat(),
            result.get("query"),
            trace.get("selected_task"),
            json.dumps(trace.get("selected_models", [])),
            trace.get("confidence_score", 0.0),
            json.dumps(result)
        )
    )
    conn.commit()
    conn.close()
