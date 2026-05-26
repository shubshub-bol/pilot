import logging
import json

logger = logging.getLogger("research_pilot.planner")

class Planner:
    """
    Planner Agent responsible for analyzing a research topic and generating
    a structured plan, with the ability to dynamically adapt mid-execution.
    """

    def __init__(self, llm_client):
        self.llm_client = llm_client

    def generate_plan(self, topic: str, long_term_context: list[dict] = None) -> dict:
        """Generates an initial research plan based on the user's topic and prior research context."""
        logger.info(f"Generating research plan for topic: '{topic}'")

        history_context_str = ""
        if long_term_context:
            history_context_str = "\nPrior related research found in long-term memory:\n"
            for item in long_term_context:
                history_context_str += f"- Topic: {item['topic']}\n  Summary: {item['summary']}\n"

        prompt = f"""
        You are the Planner Agent for ResearchPilot.
        Analyze the research topic and break it down into a highly structured, logical sequence of 3 to 5 subtasks.
        Each subtask represents a specific question or investigation area.
        
        Research Topic: "{topic}"
        {history_context_str}
        
        Generate a sequence of subtasks. For each subtask, provide:
        - `title`: Short title of what is being investigated.
        - `description`: Detailed instructions on what needs to be searched and answered.
        - `key_queries`: 2-3 search query strings to run on web search engines.
        - `target_data_points`: Specific metrics, statistics, facts, or dates the worker should extract.
        
        You MUST respond strictly in the following JSON format:
        {{
            "subtasks": [
                {{
                    "index": 1,
                    "title": "Subtask Title Here",
                    "description": "Detailed description of the investigation...",
                    "key_queries": ["query string 1", "query string 2"],
                    "target_data_points": ["fact 1 to find", "number 2 to find"]
                }},
                ...
            ]
        }}
        """

        system_instruction = "You are a methodical research planner. Decompose complex topics into clear, progressive search queries and analytical targets."
        
        try:
            plan = self.llm_client.generate_json(prompt, system_instruction=system_instruction)
            logger.info(f"Successfully generated plan containing {len(plan.get('subtasks', []))} subtasks.")
            return plan
        except Exception as e:
            logger.error(f"Error generating plan: {e}. Falling back to default plan.")
            # Fallback to simple default plan
            return {
                "subtasks": [
                    {
                        "index": 1,
                        "title": "General Overview",
                        "description": f"Gather comprehensive overview details and fundamental facts about {topic}.",
                        "key_queries": [topic],
                        "target_data_points": ["Core concepts", "Current state"]
                    },
                    {
                        "index": 2,
                        "title": "Key Advancements and Controversies",
                        "description": f"Identify recent breakthroughs, challenges, or debates surrounding {topic}.",
                        "key_queries": [f"advancements in {topic}", f"challenges of {topic}"],
                        "target_data_points": ["Breakthroughs", "Key controversies"]
                    },
                    {
                        "index": 3,
                        "title": "Future Outlook",
                        "description": f"Research future trends, predictions, and upcoming milestones for {topic}.",
                        "key_queries": [f"future of {topic}", f"{topic} trends"],
                        "target_data_points": ["Future projections", "Next milestone"]
                    }
                ]
            }

    def revise_plan(self, topic: str, current_plan: dict, executed_subtasks: list[dict], new_findings: str) -> dict:
        """
        Dynamically revises the subsequent research plan based on findings from a completed subtask.
        Can add, modify, or remove upcoming subtasks if new discoveries alter the research path.
        """
        logger.info("Evaluating subsequent plan for dynamic mid-execution revisions...")
        
        # Prepare summaries of completed subtasks
        progress_summary = ""
        for task in executed_subtasks:
            progress_summary += f"\n- Subtask {task['subtask_index']}: {task['title']} (COMPLETED)\n  Findings: {task['approved_answer'][:200]}...\n"

        prompt = f"""
        You are the Planner Agent for ResearchPilot.
        We are researching the topic: "{topic}"
        
        We have just completed a subtask and discovered new information.
        
        New Findings Discovered:
        "{new_findings}"
        
        Here is the history of completed tasks so far:
        {progress_summary}
        
        Here is the current full plan (including upcoming, unexecuted subtasks):
        {json.dumps(current_plan, indent=2)}
        
        Based on the new findings, decide if we need to revise, add, or restructure the remaining UNEXECUTED subtasks to cover new directions or skip redundant questions.
        Do NOT modify already completed subtasks. Keep their index numbers and titles exactly as is.
        Only modify, delete, or add subsequent, unexecuted subtasks. Ensure the entire set of subtasks is still sequentially ordered from index 1 to N.
        
        Respond with the updated complete list of subtasks in the exact same JSON format:
        {{
            "subtasks": [
                ...
            ]
        }}
        """

        system_instruction = "You are an adaptive research planner. Adjust subsequent plans dynamically based on intermediate search findings."
        
        try:
            revised_plan = self.llm_client.generate_json(prompt, system_instruction=system_instruction)
            logger.info("Plan revision check complete.")
            return revised_plan
        except Exception as e:
            logger.error(f"Error revising plan: {e}. Keeping current plan.")
            return current_plan
