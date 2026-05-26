import threading
import uuid
import logging
from datetime import datetime
import traceback

from config import DATABASE_PATH, MAX_CRITIC_ITERATIONS
from llm_client import LLMClient
from memory import MemoryManager
from vector_store import VectorStore
from rag_pipeline import RAGPipeline
from planner import Planner
from worker import Worker
from critic import Critic
from synthesizer import ReportSynthesizer

logger = logging.getLogger("research_pilot.job_manager")

class JobManager:
    """
    Coordinates asynchronous execution of research jobs in background threads.
    Integrates Planner, Worker, Critic, RAG, and memory modules.
    """

    def __init__(self):
        self.memory = MemoryManager()
        self.vector_store = VectorStore()
        # Active threads catalog
        self.active_jobs = {}

    def start_research_job(self, topic: str, depth: str) -> str:
        """Initiates a research job asynchronously and returns a job UUID."""
        job_id = str(uuid.uuid4())
        logger.info(f"Starting async research job {job_id} for topic: '{topic}' [depth: {depth}]")
        
        # 1. Register job in database as pending
        self.memory.create_job(job_id, topic, depth)
        
        # 2. Spawn a background thread to execute the agent pipeline
        thread = threading.Thread(target=self._run_research_pipeline, args=(job_id, topic, depth))
        self.active_jobs[job_id] = thread
        thread.start()
        
        return job_id

    def get_job_status(self, job_id: str) -> dict:
        """Retrieves current status, report, and sources of a job."""
        job = self.memory.get_job(job_id)
        if not job:
            return {"status": "not_found", "message": f"Job {job_id} does not exist."}
            
        sources = self.memory.get_sources(job_id)
        return {
            "job_id": job["job_id"],
            "topic": job["topic"],
            "depth": job["depth"],
            "status": job["status"],
            "created_at": job["created_at"],
            "finished_at": job["finished_at"],
            "report": job["report"],
            "error_message": job["error_message"],
            "sources": sources
        }

    def _run_research_pipeline(self, job_id: str, topic: str, depth: str):
        """The main agent workflow runner that executes in a background thread."""
        logger.info(f"Background thread starting for job {job_id}")
        self.memory.update_job(job_id, "running")

        try:
            # Initialize local instances of services for thread-safety
            llm_client = LLMClient()
            rag_pipeline = RAGPipeline(self.vector_store, llm_client)
            
            planner_agent = Planner(llm_client)
            worker_agent = Worker(llm_client, rag_pipeline)
            critic_agent = Critic(llm_client)
            synthesizer = ReportSynthesizer(llm_client)

            # Step 1: Check long-term memory for prior work
            logger.info("Step 1: Recalling long-term memory...")
            prior_research = self.memory.search_long_term_memory(topic)
            
            # Step 2: Generate initial research plan
            logger.info("Step 2: Generating initial research plan...")
            plan = planner_agent.generate_plan(topic, prior_research)
            self.memory.add_short_term_log(job_id, "plan_generation", None, "Initial Research Plan", plan)

            # Extract subtasks and handle depth adjustments
            subtasks = plan.get("subtasks", [])
            if depth == "shallow":
                subtasks = subtasks[:2] # restrict to top 2 for shallow depth
            elif depth == "deep":
                # Add a comprehensive comparative analysis subtask if deep depth requested
                if len(subtasks) < 5:
                    subtasks.append({
                        "index": len(subtasks) + 1,
                        "title": "Synthesis & Strategic Recommendations",
                        "description": "Synthesize all discovered facts to formulate concrete, data-backed strategic recommendations or projections.",
                        "key_queries": [f"{topic} predictions", f"{topic} analysis"],
                        "target_data_points": ["Recommendations", "Predictions"]
                    })
            
            # Rebuild plan dictionary
            current_plan = {"subtasks": subtasks}
            executed_subtasks = []

            # Step 3: Loop through and execute subtasks sequentially
            logger.info("Step 3: Executing plan subtasks...")
            subtask_idx = 0
            while subtask_idx < len(current_plan["subtasks"]):
                subtask = current_plan["subtasks"][subtask_idx]
                idx = subtask.get("index", subtask_idx + 1)
                
                # Update status of task in short term logs
                self.memory.add_short_term_log(job_id, "subtask_start", idx, subtask["title"], subtask)

                # 3a. Worker executes the subtask
                worker_output = worker_agent.execute_subtask(job_id, subtask)
                
                # 3b. Critic review loop
                approved_answer = worker_output["draft_answer"]
                critic_feedback_logs = []
                
                for attempt in range(MAX_CRITIC_ITERATIONS):
                    review = critic_agent.review_output(subtask, worker_output)
                    critic_feedback_logs.append(review)
                    
                    if review.get("status") == "APPROVED":
                        logger.info(f"Subtask {idx} approved on review attempt {attempt + 1}")
                        approved_answer = worker_output["draft_answer"]
                        break
                    else:
                        logger.info(f"Subtask {idx} failed review. Attempting revision {attempt + 1}/{MAX_CRITIC_ITERATIONS}...")
                        self.memory.add_short_term_log(
                            job_id, "critic_feedback", idx, 
                            f"Review Attempt {attempt + 1}", review
                        )
                        # Re-run worker revision
                        worker_output = critic_agent.revise_answer(subtask, worker_output, review)

                # Save the final approved findings
                self.memory.add_short_term_log(
                    job_id, "subtask_approved", idx, 
                    subtask["title"], {
                        "approved_answer": approved_answer,
                        "structured_facts": worker_output.get("structured_facts", {}),
                        "critic_reviews": critic_feedback_logs
                    }
                )

                # Track executed subtask
                executed_item = {
                    "subtask_index": idx,
                    "title": subtask["title"],
                    "description": subtask["description"],
                    "approved_answer": approved_answer,
                    "structured_facts": worker_output.get("structured_facts", {}),
                }
                executed_subtasks.append(executed_item)

                # Persist used sources
                for source in worker_output.get("sources", []):
                    self.memory.save_source(
                        job_id, 
                        url=source.get("url"),
                        title=source.get("title"),
                        relevance_score=source.get("relevance_score", 5.0)
                    )

                # 3c. Dynamic Plan Revision (adjust remaining unexecuted subtasks)
                # Ensure we have remaining tasks to revise
                if subtask_idx < len(current_plan["subtasks"]) - 1:
                    revised = planner_agent.revise_plan(
                        topic, current_plan, executed_subtasks, approved_answer
                    )
                    # Check for safety that the revised plan is valid
                    if revised and isinstance(revised, dict) and "subtasks" in revised:
                        # Identify and copy completed ones
                        new_subtasks = [t for t in revised["subtasks"] if t.get("index", 0) <= idx]
                        # Append upcoming revised subtasks
                        upcoming_revised = [t for t in revised["subtasks"] if t.get("index", 0) > idx]
                        
                        # Merge lists
                        current_plan["subtasks"] = new_subtasks + upcoming_revised
                        logger.info(f"Plan revised mid-execution! Remaining upcoming subtasks count: {len(upcoming_revised)}")
                
                subtask_idx += 1

            # Step 4: Report Synthesis
            logger.info("Step 4: Synthesizing final comprehensive report...")
            sources_list = self.memory.get_sources(job_id)
            final_report = synthesizer.synthesize(topic, executed_subtasks, sources_list)

            # Step 5: Save final report to DB and update job status
            logger.info("Step 5: Persisting completed research project...")
            self.memory.update_job(job_id, "completed", report=final_report)

            # Step 6: Generate and save summary to Long-term memory
            summary_prompt = f"""
            Generate a 1-paragraph concise executive summary of the research conducted on topic: "{topic}".
            Highlight the most important findings and dates.
            
            Report Excerpt:
            {final_report[:5000]}
            """
            summary = llm_client.generate_text(summary_prompt, "You are a concise summarizer.")
            self.memory.save_long_term_memory(topic, job_id, summary.strip(), final_report[:2000])

            # Step 7: Index the report into RAG vector store for subsequent semantic search
            logger.info("Step 7: Ingesting synthesized report back into RAG pipeline...")
            self.vector_store.add_document(
                filename=f"Research_Report_{job_id[:8]}.md",
                text=final_report,
                job_id=job_id,
                llm_client=llm_client
            )
            
            logger.info(f"Job {job_id} successfully completed all research steps!")

        except Exception as e:
            err_msg = f"Exception in research pipeline: {e}\n{traceback.format_exc()}"
            logger.error(err_msg)
            self.memory.update_job(job_id, "failed", error_message=str(e))

        finally:
            # Remove thread from active list
            self.active_jobs.pop(job_id, None)
            logger.info(f"Background thread finished for job {job_id}")
