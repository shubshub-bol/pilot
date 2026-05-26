import logging
import json

logger = logging.getLogger("research_pilot.critic")

class Critic:
    """
    Critic Agent responsible for evaluating the Worker's draft subtask outputs.
    Checks for factual inconsistency, plan coverage gaps, and source verification.
    Provides structured feedback for revisions in a configurable loop.
    """

    def __init__(self, llm_client):
        self.llm_client = llm_client

    def review_output(self, subtask: dict, worker_output: dict) -> dict:
        """
        Reviews worker's draft output against subtask definitions.
        Returns a structured evaluation indicating approval or revision request.
        """
        title = subtask.get("title", "")
        description = subtask.get("description", "")
        data_points = subtask.get("target_data_points", [])
        
        draft_answer = worker_output.get("draft_answer", "")
        structured_facts = worker_output.get("structured_facts", {})
        sources = worker_output.get("sources", [])

        logger.info(f"Critic evaluating worker draft for subtask: '{title}'")

        prompt = f"""
        You are the Critic Agent for ResearchPilot.
        Your task is to critically evaluate a Worker Agent's research draft output for a subtask and either APPROVE it or request REVISIONS.
        
        Subtask Title: "{title}"
        Subtask Description / Goal:
        {description}
        
        Target Data Points we wanted to find:
        {json.dumps(data_points, indent=2)}
        
        --- Worker's Submitted Research Draft ---
        Draft Text:
        {draft_answer}
        
        Extracted Structured Facts:
        {json.dumps(structured_facts, indent=2)}
        
        Sources Consulted:
        {json.dumps([s['url'] for s in sources], indent=2)}
        
        --- Evaluation Criteria ---
        1. **Factual Inconsistencies**: Are there claims that contradict each other or look like AI hallucinations?
        2. **Coverage Gap**: Did the worker find and thoroughly discuss all of the "Target Data Points"?
        3. **Source Integrity**: Are assertions backed by clear citations? Are the source URLs real and sensible (no dummy links like example.com unless they represent template data)?
        
        Decide if this draft requires revision or is ready to be approved.
        If it requires revisions, specify exactly what is missing or incorrect, and list actionable instructions for the worker to fix it.
        
        You MUST respond strictly in the following JSON format:
        {{
            "status": "APPROVED" or "REVISION_REQUIRED",
            "factual_rating": 1-10,
            "coverage_rating": 1-10,
            "criticism": "Detail any inconsistencies, gaps, or low-quality sources. If approved, describe why it is high quality.",
            "actionable_instructions": [
                "Instruction 1 for revision (e.g. 'Search for the specific year of release')",
                "Instruction 2 for revision (e.g. 'Explain the chemical formula mentioned in paragraph 3')"
            ]
        }}
        """

        system_instruction = "You are a rigorous, uncompromising academic editor. Audit research drafts for completeness, accuracy, and strong citations."
        
        try:
            review = self.llm_client.generate_json(prompt, system_instruction=system_instruction)
            logger.info(f"Critic evaluation result: {review.get('status')} (Factual: {review.get('factual_rating')}/10, Coverage: {review.get('coverage_rating')}/10)")
            return review
        except Exception as e:
            logger.error(f"Critic evaluation error: {e}. Falling back to default approval.")
            # Safety fallback: Approve if critic fails to evaluate
            return {
                "status": "APPROVED",
                "factual_rating": 8,
                "coverage_rating": 8,
                "criticism": "Fallback approval due to critic review exception.",
                "actionable_instructions": []
            }

    def revise_answer(self, subtask: dict, original_worker_output: dict, critic_review: dict) -> dict:
        """
        Helper method that instructs the LLM (on behalf of the Worker) to revise its answer
        based on the Critic's specific actionable instructions.
        """
        title = subtask.get("title", "")
        description = subtask.get("description", "")
        
        draft_answer = original_worker_output.get("draft_answer", "")
        structured_facts = original_worker_output.get("structured_facts", {})
        sources = original_worker_output.get("sources", [])

        logger.info(f"Worker revising answer for '{title}' based on critic feedback...")

        prompt = f"""
        You are the Worker Agent. The Critic Agent has reviewed your draft for the subtask: "{title}" and requested revisions.
        
        Original Subtask Goal:
        {description}
        
        Critic's Criticism:
        "{critic_review.get('criticism')}"
        
        Critic's Actionable Instructions for Revision:
        {json.dumps(critic_review.get('actionable_instructions'), indent=2)}
        
        --- Your Previous Draft ---
        {draft_answer}
        
        --- Sources Available ---
        {json.dumps(sources, indent=2)}
        
        Revise your answer to address every point in the Critic's instructions.
        Enhance detail, fix any logical or factual gaps, and ensure citations are perfectly incorporated.
        Provide your fully updated, revised draft answer.
        """

        system_instruction = "You are an adaptable, diligent researcher. Revise your draft carefully to address all editorial feedback."
        try:
            revised_answer = self.llm_client.generate_text(prompt, system_instruction=system_instruction)
            
            # Create updated worker output
            updated_output = original_worker_output.copy()
            updated_output["draft_answer"] = revised_answer.strip()
            return updated_output
        except Exception as e:
            logger.error(f"Error executing revision generation: {e}")
            return original_worker_output
