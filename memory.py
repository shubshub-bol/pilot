import sqlite3
import json
import logging
import os
from datetime import datetime
import config

logger = logging.getLogger("research_pilot.memory")

class MemoryManager:
    """Manages short-term and long-term memory persisted in SQLite."""

    def __init__(self, db_path: str = None):
        self.db_path = db_path or config.DATABASE_PATH
        self.initialize_db()

    def get_connection(self):
        """Returns a connection to the SQLite database."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def initialize_db(self):
        """Initializes the database schema if it doesn't exist."""
        conn = self.get_connection()
        cursor = conn.cursor()

        # Jobs table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                topic TEXT NOT NULL,
                depth TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                finished_at TEXT,
                report TEXT,
                error_message TEXT
            )
        """)

        # Short-term Memory (scratchpad / intermediate steps of a single research session)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS short_term_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                step_type TEXT NOT NULL, -- 'plan', 'subtask_draft', 'critic_feedback', 'subtask_approved'
                subtask_index INTEGER,
                title TEXT,
                content TEXT NOT NULL, -- JSON formatted payload or raw text
                created_at TEXT NOT NULL,
                FOREIGN KEY (job_id) REFERENCES jobs (job_id) ON DELETE CASCADE
            )
        """)

        # Long-term Memory (persistent catalog of previous research projects)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS long_term_memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT NOT NULL UNIQUE,
                job_id TEXT NOT NULL,
                summary TEXT NOT NULL,
                report_excerpt TEXT,
                created_at TEXT NOT NULL
            )
        """)

        # Sources table (all websites/sources consulted across jobs)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                url TEXT NOT NULL,
                title TEXT,
                snippet TEXT,
                relevance_score REAL DEFAULT 0.0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (job_id) REFERENCES jobs (job_id) ON DELETE CASCADE,
                UNIQUE(job_id, url)
            )
        """)

        conn.commit()
        conn.close()
        logger.info(f"Database initialized at {self.db_path}")

    # --- JOB OPERATIONS ---

    def create_job(self, job_id: str, topic: str, depth: str):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO jobs (job_id, topic, depth, status, created_at) VALUES (?, ?, ?, ?, ?)",
            (job_id, topic, depth, "pending", datetime.now().isoformat())
        )
        conn.commit()
        conn.close()

    def update_job(self, job_id: str, status: str, report: str = None, error_message: str = None):
        conn = self.get_connection()
        cursor = conn.cursor()
        now = datetime.now().isoformat() if status in ["completed", "failed"] else None
        
        if report is not None:
            cursor.execute(
                "UPDATE jobs SET status = ?, report = ?, finished_at = ? WHERE job_id = ?",
                (status, report, now, job_id)
            )
        elif error_message is not None:
            cursor.execute(
                "UPDATE jobs SET status = ?, error_message = ?, finished_at = ? WHERE job_id = ?",
                (status, error_message, now, job_id)
            )
        else:
            cursor.execute(
                "UPDATE jobs SET status = ? WHERE job_id = ?",
                (status, job_id)
            )
        conn.commit()
        conn.close()

    def get_job(self, job_id: str) -> dict:
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        row = cursor.fetchone()
        conn.close()
        if row:
            return dict(row)
        return None

    # --- SHORT-TERM MEMORY (LOGS) ---

    def add_short_term_log(self, job_id: str, step_type: str, subtask_index: int, title: str, content: str | dict):
        if isinstance(content, dict):
            content_str = json.dumps(content)
        else:
            content_str = str(content)

        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO short_term_logs (job_id, step_type, subtask_index, title, content, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (job_id, step_type, subtask_index, title, content_str, datetime.now().isoformat())
        )
        conn.commit()
        conn.close()

    def get_short_term_logs(self, job_id: str) -> list[dict]:
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM short_term_logs WHERE job_id = ? ORDER BY id ASC",
            (job_id,)
        )
        rows = cursor.fetchall()
        conn.close()
        
        logs = []
        for r in rows:
            d = dict(r)
            try:
                d["content"] = json.loads(d["content"])
            except json.JSONDecodeError:
                pass # keep as string
            logs.append(d)
        return logs

    # --- LONG-TERM MEMORY ---

    def save_long_term_memory(self, topic: str, job_id: str, summary: str, report_excerpt: str):
        conn = self.get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute(
                """
                INSERT OR REPLACE INTO long_term_memory (topic, job_id, summary, report_excerpt, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (topic, job_id, summary, report_excerpt, datetime.now().isoformat())
            )
            conn.commit()
        except Exception as e:
            logger.error(f"Error saving long-term memory: {e}")
        finally:
            conn.close()

    def search_long_term_memory(self, query: str) -> list[dict]:
        """
        Simple text-based keyword matching search as a fallback / primary recall mechanism.
        For high quality semantic search, we also embed completed executive summaries
        into the main RAG vector database.
        """
        conn = self.get_connection()
        cursor = conn.cursor()
        # Simple LIKE query over previous topics
        cursor.execute(
            "SELECT * FROM long_term_memory WHERE topic LIKE ? OR summary LIKE ? ORDER BY id DESC LIMIT 3",
            (f"%{query}%", f"%{query}%")
        )
        rows = cursor.fetchall()
        conn.close()
        return [dict(r) for r in rows]

    # --- SOURCES MANAGEMENT ---

    def save_source(self, job_id: str, url: str, title: str = None, snippet: str = None, relevance_score: float = 0.0):
        conn = self.get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute(
                """
                INSERT INTO sources (job_id, url, title, snippet, relevance_score, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id, url) DO UPDATE SET
                    title = COALESCE(excluded.title, title),
                    snippet = COALESCE(excluded.snippet, snippet),
                    relevance_score = MAX(relevance_score, excluded.relevance_score)
                """,
                (job_id, url, title, snippet, relevance_score, datetime.now().isoformat())
            )
            conn.commit()
        except Exception as e:
            logger.error(f"Error saving source: {e}")
        finally:
            conn.close()

    def get_sources(self, job_id: str) -> list[dict]:
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT url, title, relevance_score FROM sources WHERE job_id = ? ORDER BY relevance_score DESC",
            (job_id,)
        )
        rows = cursor.fetchall()
        conn.close()
        return [dict(r) for r in rows]
