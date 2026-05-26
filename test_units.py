import unittest
import os
import json
import sqlite3
import numpy as np

# Set dummy environment variable before imports to ensure clean loading
os.environ["LLM_PROVIDER"] = "gemini"
os.environ["GEMINI_API_KEY"] = "mock_key_for_unit_tests"
os.environ["DATABASE_PATH"] = "test_research_pilot.db"

import config
from memory import MemoryManager
from vector_store import VectorStore
from planner import Planner

class TestResearchPilotModules(unittest.TestCase):

    def setUp(self):
        # Paths
        self.db_path = "test_research_pilot.db"
        # Cleanup past test DB
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def tearDown(self):
        # Cleanup test DB
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_config_loading(self):
        """Verifies environment variables load and validate correctly."""
        self.assertEqual(config.LLM_PROVIDER, "gemini")
        self.assertEqual(config.GEMINI_API_KEY, "mock_key_for_unit_tests")
        # Validation should succeed since GEMINI_API_KEY is present
        try:
            config.validate_config()
        except ValueError:
            self.fail("validate_config raised ValueError unexpectedly!")

    def test_memory_sqlite_operations(self):
        """Tests SQLite session creation, step logging, and long-term recall storage."""
        memory = MemoryManager(db_path=self.db_path)
        job_id = "test-job-uuid-123"
        topic = "Test Topic"
        depth = "shallow"

        # Test job creation
        memory.create_job(job_id, topic, depth)
        job = memory.get_job(job_id)
        self.assertIsNotNone(job)
        self.assertEqual(job["status"], "pending")
        self.assertEqual(job["topic"], topic)

        # Test state update
        memory.update_job(job_id, "completed", report="Test Final Report text")
        job = memory.get_job(job_id)
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["report"], "Test Final Report text")

        # Test short term logs
        step_content = {"plan": "Sample step description"}
        memory.add_short_term_log(job_id, "plan_generation", 1, "Plan Title", step_content)
        logs = memory.get_short_term_logs(job_id)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["step_type"], "plan_generation")
        self.assertEqual(logs[0]["content"], step_content)

        # Test long-term recall catalog
        memory.save_long_term_memory(topic, job_id, "Relevance summary of test topic", "Report snippet")
        results = memory.search_long_term_memory("Test")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["topic"], topic)

    def test_vector_store_chunking(self):
        """Verifies sliding window character chunking splits on space boundaries cleanly."""
        store = VectorStore(db_path=self.db_path)
        sample_text = "This is a simple sample text to check if the sliding window character split is functioning correctly and breaking paragraphs on words boundaries."
        
        # Test basic splitting
        chunks = store.chunk_text(sample_text, chunk_size=30, chunk_overlap=10)
        self.assertTrue(len(chunks) > 1)
        # Verify sentences are stitched and present
        self.assertTrue(all(isinstance(c, str) for c in chunks))
        self.assertTrue(any("sliding" in c for c in chunks))

    def test_vector_store_similarity_math(self):
        """Tests cosine similarity calculations inside the custom NumPy search layer."""
        store = VectorStore(db_path=self.db_path)
        
        conn = store.get_connection()
        cursor = conn.cursor()
        
        # Create a document
        cursor.execute("INSERT INTO documents (filename, content) VALUES (?, ?)", ("doc1.txt", "Text body"))
        doc_id = cursor.lastrowid
        
        # Insert raw float vectors
        v1 = [1.0, 0.0, 0.0]
        v2 = [0.0, 1.0, 0.0]
        
        cursor.execute(
            "INSERT INTO document_chunks (document_id, chunk_index, chunk_text, embedding_json) VALUES (?, ?, ?, ?)",
            (doc_id, 0, "Chunk text 1", json.dumps(v1))
        )
        cursor.execute(
            "INSERT INTO document_chunks (document_id, chunk_index, chunk_text, embedding_json) VALUES (?, ?, ?, ?)",
            (doc_id, 1, "Chunk text 2", json.dumps(v2))
        )
        conn.commit()
        conn.close()

        # Query vector: close to v1 [1.0, 0.1, 0.0]
        query = [1.0, 0.1, 0.0]
        results = store.similarity_search(query, top_k=2)
        
        self.assertEqual(len(results), 2)
        # Chunk text 1 should have higher score (closer cosine angle)
        self.assertEqual(results[0]["text"], "Chunk text 1")
        self.assertTrue(results[0]["score"] > results[1]["score"])

if __name__ == "__main__":
    unittest.main()
