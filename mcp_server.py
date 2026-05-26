import json
import logging
from fastmcp import FastMCP

from job_manager import JobManager
from llm_client import LLMClient
from critic import Critic

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("research_pilot.mcp_server")

# Create a FastMCP instance
mcp = FastMCP("ResearchPilot")
job_manager = JobManager()

@mcp.tool()
def start_research(topic: str, depth: str = "standard") -> str:
    """
    Initiates an asynchronous research job on a given topic and returns a job identifier.

    Args:
        topic: The natural language research topic or query.
        depth: The search depth ('shallow' | 'standard' | 'deep'). Defaults to 'standard'.
    """
    logger.info(f"MCP Tool call 'start_research' for topic: {topic}")
    
    if depth not in ["shallow", "standard", "deep"]:
        depth = "standard"
        
    try:
        job_id = job_manager.start_research_job(topic, depth)
        return json.dumps({
            "job_id": job_id,
            "status": "pending",
            "message": f"Async research job successfully created. Check status using get_report with job_id: {job_id}"
        }, indent=2)
    except Exception as e:
        logger.error(f"Error starting job: {e}")
        return json.dumps({
            "job_id": None,
            "status": "failed",
            "error": str(e)
        }, indent=2)

@mcp.tool()
def get_report(job_id: str) -> str:
    """
    Returns the completed report and current status for a given job.
    Handles pending, running, completed, and failed jobs gracefully.

    Args:
        job_id: The unique research job identifier.
    """
    logger.info(f"MCP Tool call 'get_report' for job_id: {job_id}")
    
    try:
        job_data = job_manager.get_job_status(job_id)
        if job_data.get("status") == "not_found":
            return json.dumps({
                "job_id": job_id,
                "status": "not_found",
                "error": f"Research job with identifier {job_id} does not exist."
            }, indent=2)
            
        response = {
            "job_id": job_data["job_id"],
            "status": job_data["status"],
            "topic": job_data["topic"],
            "created_at": job_data["created_at"],
            "finished_at": job_data["finished_at"]
        }

        if job_data["status"] == "completed":
            response["report"] = job_data["report"]
            response["sources"] = [s["url"] for s in job_data.get("sources", [])]
        elif job_data["status"] == "failed":
            response["error"] = job_data["error_message"]
        elif job_data["status"] in ["pending", "running"]:
            response["message"] = "Research in progress. Please query again in a few moments."
            
        return json.dumps(response, indent=2)
    except Exception as e:
        logger.error(f"Error retrieving report for job {job_id}: {e}")
        return json.dumps({
            "job_id": job_id,
            "status": "error",
            "error": str(e)
        }, indent=2)

@mcp.tool()
def list_sources(job_id: str) -> str:
    """
    Returns all sources and websites consulted during a given research job.

    Args:
        job_id: The unique research job identifier.
    """
    logger.info(f"MCP Tool call 'list_sources' for job_id: {job_id}")
    
    try:
        job_data = job_manager.get_job_status(job_id)
        if job_data.get("status") == "not_found":
            return json.dumps({
                "job_id": job_id,
                "status": "not_found",
                "error": f"Research job with identifier {job_id} does not exist."
            }, indent=2)

        sources = []
        for s in job_data.get("sources", []):
            sources.append({
                "url": s["url"],
                "title": s["title"],
                "relevance_score": s["relevance_score"]
            })
            
        return json.dumps({
            "job_id": job_id,
            "status": job_data["status"],
            "sources": sources
        }, indent=2)
    except Exception as e:
        logger.error(f"Error listing sources for job {job_id}: {e}")
        return json.dumps({
            "job_id": job_id,
            "status": "error",
            "error": str(e)
        }, indent=2)

@mcp.tool()
def critique_report(report_text: str) -> str:
    """
    Runs the Critic agent on any externally provided report text and returns structured feedback.

    Args:
        report_text: The full text of the report to critique.
    """
    logger.info("MCP Tool call 'critique_report'")
    
    if not report_text or not report_text.strip():
        return json.dumps({
            "status": "ERROR",
            "criticism": "Provided report text is empty.",
            "actionable_instructions": []
        }, indent=2)
        
    try:
        llm_client = LLMClient()
        critic = Critic(llm_client)
        
        # Structure a generic subtask for auditing
        subtask = {
            "title": "External Audit",
            "description": "Assess the overall accuracy, coverage of crucial facts, and source grounding of the provided research document.",
            "target_data_points": ["Clarity", "Factual Density", "Grounding"]
        }
        worker_output = {
            "draft_answer": report_text,
            "structured_facts": {},
            "sources": []
        }
        
        review = critic.review_output(subtask, worker_output)
        return json.dumps(review, indent=2)
    except Exception as e:
        logger.error(f"Error during critique_report: {e}")
        return json.dumps({
            "status": "ERROR",
            "error": str(e)
        }, indent=2)

if __name__ == "__main__":
    logger.info("Starting ResearchPilot MCP server...")
    mcp.run()
