import sqlite3
import json
import logging
import numpy as np
from pypdf import PdfReader
import config

logger = logging.getLogger("research_pilot.vector_store")

class VectorStore:
    """A lightweight vector database built on top of SQLite and NumPy for similarity calculations."""

    def __init__(self, db_path: str = None):
        self.db_path = db_path or config.DATABASE_PATH
        self.initialize_tables()

    def get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def initialize_tables(self):
        conn = self.get_connection()
        cursor = conn.cursor()

        # Documents table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT, -- Optional, links document to specific research session
                filename TEXT NOT NULL,
                content TEXT NOT NULL
            )
        """)

        # Chunks table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                chunk_text TEXT NOT NULL,
                embedding_json TEXT NOT NULL, -- Stored as a JSON string of float values
                FOREIGN KEY (document_id) REFERENCES documents (id) ON DELETE CASCADE
            )
        """)

        conn.commit()
        conn.close()

    def chunk_text(self, text: str, chunk_size: int = None, chunk_overlap: int = None) -> list[str]:
        """
        Splits text into chunks using a character-based sliding window.
        Attempts to split on word boundaries to preserve sentences.
        """
        chunk_size = chunk_size or config.RAG_CHUNK_SIZE
        chunk_overlap = chunk_overlap or config.RAG_CHUNK_OVERLAP

        if chunk_size <= 0:
            return [text]

        if not text or not text.strip():
            return []

        chunks = []
        words = text.split()
        current_chunk = []
        current_length = 0

        for word in words:
            current_chunk.append(word)
            current_length += len(word) + 1 # +1 for space

            if current_length >= chunk_size:
                chunks.append(" ".join(current_chunk))
                # Rollback words for overlap
                overlap_length = 0
                overlap_words = []
                for w in reversed(current_chunk):
                    overlap_words.insert(0, w)
                    overlap_length += len(w) + 1
                    if overlap_length >= chunk_overlap:
                        break
                current_chunk = overlap_words
                current_length = overlap_length

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        logger.info(f"Chunked text into {len(chunks)} chunks (size: {chunk_size}, overlap: {chunk_overlap})")
        return chunks

    def add_document(self, filename: str, text: str, job_id: str = None, llm_client = None) -> int:
        """Chunks and embeds a document, then saves it to the vector store."""
        if not text or not text.strip():
            logger.warning(f"Empty text provided for {filename}")
            return -1

        conn = self.get_connection()
        cursor = conn.cursor()

        # Insert document metadata
        cursor.execute(
            "INSERT INTO documents (job_id, filename, content) VALUES (?, ?, ?)",
            (job_id, filename, text)
        )
        doc_id = cursor.lastrowid
        conn.commit()

        # Split into chunks
        chunks = self.chunk_text(text)

        # Generate embeddings and save chunks
        for idx, chunk in enumerate(chunks):
            if llm_client:
                try:
                    embedding = llm_client.get_embeddings(chunk)
                except Exception as e:
                    logger.error(f"Error getting embedding for chunk {idx}: {e}")
                    embedding = [0.0] * 768
            else:
                # If no LLM client is passed (e.g. testing), use dummy 768 dim vector
                embedding = [0.0] * 768

            cursor.execute(
                "INSERT INTO document_chunks (document_id, chunk_index, chunk_text, embedding_json) VALUES (?, ?, ?, ?)",
                (doc_id, idx, chunk, json.dumps(embedding))
            )
        
        conn.commit()
        conn.close()
        logger.info(f"Successfully ingested {filename} (ID: {doc_id}) with {len(chunks)} chunks.")
        return doc_id

    def ingest_pdf(self, pdf_path: str, job_id: str = None, llm_client = None) -> int:
        """Parses a PDF file and loads its contents into the vector store."""
        logger.info(f"Ingesting PDF: {pdf_path}")
        try:
            reader = PdfReader(pdf_path)
            text_parts = []
            for i, page in enumerate(reader.pages):
                extracted = page.extract_text()
                if extracted:
                    text_parts.append(extracted)
            
            full_text = "\n\n--- Page Break ---\n\n".join(text_parts)
            filename = os.path.basename(pdf_path)
            return self.add_document(filename, full_text, job_id=job_id, llm_client=llm_client)
        except Exception as e:
            logger.error(f"Failed to parse PDF {pdf_path}: {e}")
            raise e

    def similarity_search(self, query_vector: list[float], top_k: int = None, job_id: str = None) -> list[dict]:
        """
        Computes cosine similarity between the query vector and stored chunks.
        Optionally filters results by job_id.
        """
        top_k = top_k or config.RAG_TOP_K
        conn = self.get_connection()
        cursor = conn.cursor()

        # Load all chunks, optionally filtering by job_id
        if job_id:
            cursor.execute("""
                SELECT c.id, c.chunk_text, c.embedding_json, d.filename
                FROM document_chunks c
                JOIN documents d ON c.document_id = d.id
                WHERE d.job_id = ?
            """, (job_id,))
        else:
            cursor.execute("""
                SELECT c.id, c.chunk_text, c.embedding_json, d.filename
                FROM document_chunks c
                JOIN documents d ON c.document_id = d.id
            """)

        rows = cursor.fetchall()
        conn.close()

        if not rows:
            return []

        # Parse query vector to numpy
        q_vec = np.array(query_vector, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)

        if q_norm == 0:
            return []

        results = []
        for row in rows:
            emb_list = json.loads(row["embedding_json"])
            c_vec = np.array(emb_list, dtype=np.float32)
            c_norm = np.linalg.norm(c_vec)
            
            if c_norm == 0:
                similarity = 0.0
            else:
                similarity = float(np.dot(q_vec, c_vec) / (q_norm * c_norm))

            results.append({
                "chunk_id": row["id"],
                "filename": row["filename"],
                "text": row["chunk_text"],
                "score": similarity
            })

        # Sort by similarity score descending
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
