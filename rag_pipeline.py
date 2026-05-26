import logging
import config

logger = logging.getLogger("research_pilot.rag_pipeline")

class RAGPipeline:
    """
    Executes the Retrieval-Augmented Generation retrieval and re-ranking workflow.
    Ensures high-relevance chunks are selected using a Judge LLM re-ranking step.
    """

    def __init__(self, vector_store, llm_client):
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.relevance_threshold = config.RAG_RELEVANCE_THRESHOLD

    def retrieve_and_rerank(self, query: str, top_k: int = None, job_id: str = None) -> list[dict]:
        """
        Retrieves top-K chunks by vector cosine similarity, then utilizes the LLM
        to re-rank and filter them based on semantic relevance to the query.
        """
        top_k = top_k or config.RAG_TOP_K
        logger.info(f"RAG retrieval query: '{query}'")

        # 1. Embed query
        try:
            query_vector = self.llm_client.get_embeddings(query)
        except Exception as e:
            logger.error(f"Failed to embed query: {e}. Falling back to empty retrieval.")
            return []

        # 2. Similarity search (retrieve raw top-k)
        # Fetching a slightly larger pool (e.g. top_k * 2) gives the re-ranker more options!
        raw_top_k = top_k * 2
        raw_results = self.vector_store.similarity_search(query_vector, top_k=raw_top_k, job_id=job_id)
        
        if not raw_results:
            logger.info("No documents found in vector store.")
            return []

        logger.info(f"Retrieved {len(raw_results)} candidate chunks via cosine similarity. Commencing LLM re-ranking...")

        # 3. LLM-based Re-ranking / Relevance Filtering
        # Bundle chunks together to evaluate them in a single prompt (efficient and cost-effective)
        rerank_prompt = f"""
        You are an expert information retriever. Your task is to evaluate the relevance of the retrieved text chunks to the User Query.
        
        User Query: "{query}"
        
        Evaluate the following text chunks. For each chunk, assign a relevance score from 0.0 to 10.0:
        - 10.0: The chunk perfectly and directly answers the query.
        - 7.0-9.0: The chunk contains strong, highly useful factual details directly related to the query.
        - 4.0-6.0: The chunk is tangentially related or has minor context, but does not directly answer the query.
        - 0.0-3.0: The chunk is irrelevant, containing completely unrelated topic matter.
        
        Text Chunks to Evaluate:
        """
        
        for idx, item in enumerate(raw_results):
            rerank_prompt += f"\n--- CHUNK ID: {idx} (Source: {item['filename']}) ---\n{item['text']}\n"
            
        rerank_prompt += """
        Determine the score and a brief 1-sentence explanation of relevance for each chunk.
        You MUST return your answer strictly as a valid JSON object in this format:
        {
            "evaluations": [
                {
                    "chunk_idx": 0,
                    "score": 8.5,
                    "reason": "Contains direct statistics regarding the topic."
                },
                ...
            ]
        }
        """

        try:
            system_instruction = "You are a precise search relevance rater. Evaluate candidate passages objectively."
            evaluation = self.llm_client.generate_json(rerank_prompt, system_instruction=system_instruction)
            
            # Map LLM evaluations back to results
            evals = evaluation.get("evaluations", [])
            idx_to_eval = {e["chunk_idx"]: e for e in evals}
            
            reranked_results = []
            for idx, item in enumerate(raw_results):
                eval_data = idx_to_eval.get(idx)
                if eval_data:
                    item["relevance_score"] = float(eval_data.get("score", 0.0))
                    item["relevance_reason"] = eval_data.get("reason", "")
                else:
                    # Fallback score if LLM missed it
                    item["relevance_score"] = float(item["score"] * 10.0)
                    item["relevance_reason"] = "Fallback score based on vector similarity."
                
                # Filter out low relevance chunks
                if item["relevance_score"] >= self.relevance_threshold:
                    reranked_results.append(item)
                else:
                    logger.debug(f"Filtered out chunk {idx} (score: {item['relevance_score']} < {self.relevance_threshold})")

            # Sort by relevance score descending
            reranked_results.sort(key=lambda x: x["relevance_score"], reverse=True)
            
            logger.info(f"Re-ranking complete. Retained {len(reranked_results)} chunks above relevance threshold ({self.relevance_threshold}/10).")
            return reranked_results[:top_k]

        except Exception as e:
            logger.error(f"Re-ranking failed: {e}. Falling back to raw cosine similarity rankings.")
            # Fallback: Use cosine similarity score multiplied by 10 to fit same 0-10 scale
            fallback_results = []
            for item in raw_results:
                item["relevance_score"] = float(item["score"] * 10.0)
                item["relevance_reason"] = "Fallback rating due to LLM re-ranking failure."
                fallback_results.append(item)
            return fallback_results[:top_k]
