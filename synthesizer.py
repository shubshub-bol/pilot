import logging
import json

logger = logging.getLogger("research_pilot.synthesizer")

class ReportSynthesizer:
    """
    ReportSynthesizer is responsible for taking all approved subtask answers,
    critic inputs, and sources, and compiling them into a beautiful, cohesive,
    fully-cited Markdown research report.
    """

    def __init__(self, llm_client):
        self.llm_client = llm_client

    def synthesize(self, topic: str, subtasks: list[dict], sources: list[dict]) -> str:
        """
        Assembles worker findings and generates a comprehensive, professional markdown report
        including an executive summary, structured narrative sections, and a sources bibliography.
        """
        logger.info(f"Synthesizing final research report for topic: '{topic}'")

        # 1. Structure the inputs for the LLM
        subtasks_data_str = ""
        for s in subtasks:
            subtasks_data_str += f"""
=========================================
SUBTASK {s.get('subtask_index')}: {s.get('title')}
Description: {s.get('description')}
Approved Answer Findings:
{s.get('approved_answer')}

Structured Facts Extracted:
{json.dumps(s.get('structured_facts'), indent=2)}
=========================================
"""

        # Deduplicate and sort sources by relevance score
        unique_sources = {}
        for src in sources:
            url = src.get("url")
            if url:
                # Keep source with highest relevance score
                existing = unique_sources.get(url)
                if not existing or src.get("relevance_score", 0) > existing.get("relevance_score", 0):
                    unique_sources[url] = src

        sorted_sources = sorted(unique_sources.values(), key=lambda x: x.get("relevance_score", 0.0), reverse=True)
        sources_str = json.dumps(sorted_sources, indent=2)

        prompt = f"""
        You are the Report Synthesizer for ResearchPilot.
        Your task is to compile all the approved research subtask results into a professional, cohesive, and comprehensive research report.
        
        Research Topic: "{topic}"
        
        Approved Research Findings per Subtask:
        {subtasks_data_str}
        
        Sources Catalog:
        {sources_str}
        
        Create a polished Markdown research report with the following structure:
        1. **Title**: A professional, descriptive title at the top (H1).
        2. **Executive Summary**: A high-impact, 2-3 paragraph overview (H2) capturing the core discoveries, central metrics, key dates, and final conclusions.
        3. **Detailed Research Analysis**:
           - Create a dedicated H2 section for each subtask.
           - Weave the approved subtask answers into a smooth, narrative flow. Do not just copy-paste; polish the transitions and tone to make it read like a singular, expert analyst report.
           - Ensure all statistics, dates, and assertions are backed by in-line URL or file source citations in parentheses (e.g. "(Qualcomm, 2026)" or "(file:///doc.pdf)" or "(wikipedia.org)").
        4. **Sources & Bibliography**:
           - Create a clean H2 section listing all sources.
           - Format each source beautifully as a bulleted markdown list item, including the page Title, a clickable URL link, and the relevance score.
           - Example: `* [Qualcomm Oryon Specifications](https://qualcomm.com/oryon) (Relevance: 8.5/10)`
        
        Make the report look extremely premium, using blockquotes, bullet points, and markdown tables where appropriate.
        Do not use vague placeholders. All sections must be fully written out.
        """

        system_instruction = "You are a senior principal research analyst. Synthesize separate findings into a highly coherent, authoritative, and brilliantly formatted document."
        
        try:
            final_report = self.llm_client.generate_text(prompt, system_instruction=system_instruction)
            logger.info("Final report synthesis complete.")
            return final_report
        except Exception as e:
            logger.error(f"Error during report synthesis: {e}")
            # Fallback report compilation
            fallback = f"# Research Report: {topic}\n\n## Executive Summary\nSummary compile failed due to an error: {e}.\n\n## Research Findings\n"
            for s in subtasks:
                fallback += f"### {s.get('title')}\n{s.get('approved_answer')}\n\n"
            fallback += "\n## Sources\n"
            for src in sorted_sources:
                fallback += f"- [{src.get('title', src.get('url'))}]({src.get('url')})\n"
            return fallback
