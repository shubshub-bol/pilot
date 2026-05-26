import logging
import time
import requests
import json
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
import config

logger = logging.getLogger("research_pilot.worker")

class Worker:
    """
    Worker Agent responsible for executing individual research subtasks.
    Equipped with Web Search, Webpage Summarizer, and Structured Data Extraction tools.
    Handles network and tool failures gracefully with retry and fallback strategies.
    """

    def __init__(self, llm_client, rag_pipeline=None):
        self.llm_client = llm_client
        self.rag_pipeline = rag_pipeline
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }

    # --- TOOL 1: WEB SEARCH ---

    def web_search(self, query: str, max_results: int = 5, retries: int = 3) -> list[dict]:
        """
        Queries DuckDuckGo search.
        Handles API/Network exceptions with retry backoff and fallback query simplification.
        """
        logger.info(f"Executing web_search tool for: '{query}'")
        for attempt in range(retries):
            try:
                # Use DDGS context manager
                with DDGS() as ddgs:
                    results = list(ddgs.text(query, max_results=max_results))
                    if results:
                        formatted_results = []
                        for r in results:
                            formatted_results.append({
                                "title": r.get("title", ""),
                                "url": r.get("href", ""),
                                "snippet": r.get("body", "")
                            })
                        return formatted_results
            except Exception as e:
                logger.warning(f"Web search attempt {attempt + 1} failed: {e}")
                if attempt < retries - 1:
                    time.sleep(1.5 * (attempt + 1)) # Exponential backoff
                else:
                    logger.error("Web search tool exhausted all retries. Attempting simplified query fallback...")
                    # Fallback: Try a simplified query (e.g. strip keywords or take first 3 words)
                    simplified = " ".join(query.split()[:3])
                    try:
                        with DDGS() as ddgs:
                            results = list(ddgs.text(simplified, max_results=3))
                            if results:
                                return [{"title": r.get("title", ""), "url": r.get("href", ""), "snippet": r.get("body", "")} for r in results]
                    except Exception as fallback_err:
                        logger.error(f"Search fallback also failed: {fallback_err}")
        return []

    # --- TOOL 2: WEBPAGE SUMMARIZER ---

    def webpage_summarizer(self, url: str, query_context: str = None) -> str:
        """
        Fetches webpage HTML, cleans it using BeautifulSoup,
        and uses the LLM to generate a concise summary relevant to the query context.
        """
        logger.info(f"Executing webpage_summarizer tool for: {url}")
        try:
            response = requests.get(url, headers=self.headers, timeout=10)
            if response.status_code != 200:
                logger.warning(f"Failed to fetch {url}, status code: {response.status_code}")
                return f"[Error: Status code {response.status_code} while fetching webpage]"

            # Parse and clean HTML
            soup = BeautifulSoup(response.text, "html.parser")
            
            # Remove script, style, header, footer elements
            for element in soup(["script", "style", "header", "footer", "nav"]):
                element.decompose()
                
            # Get text from common paragraph and list tags
            text_blocks = []
            for tag in soup.find_all(["p", "h1", "h2", "h3", "li"]):
                txt = tag.get_text().strip()
                if len(txt) > 20: # skip tiny fragments
                    text_blocks.append(txt)
            
            full_text = "\n".join(text_blocks)[:10000] # limit to 10k chars to fit LLM window safely
            
            if not full_text.strip():
                return "[Error: Webpage contained no readable text body]"

            # Summarize using LLM
            prompt = f"""
            Summarize the content of the following webpage.
            Focus particularly on details that are relevant to this context/topic: "{query_context or 'General Information'}"
            
            Webpage URL: {url}
            
            Webpage Text Content (Excerpt):
            {full_text}
            """
            system_instruction = "You are a precise researcher. Summarize the text, retaining critical figures, facts, and citations."
            summary = self.llm_client.generate_text(prompt, system_instruction=system_instruction)
            return summary.strip()

        except Exception as e:
            logger.error(f"Webpage summarizer failed for {url}: {e}")
            return f"[Error summarizing webpage: {e}]"

    # --- TOOL 3: STRUCTURED DATA EXTRACTOR ---

    def structured_extractor(self, text: str, target_fields: list[str]) -> dict:
        """
        Uses the LLM to extract key facts, figures, dates, and statistics
        from text content into a structured JSON schema.
        """
        logger.info(f"Executing structured_extractor tool for fields: {target_fields}")
        if not text or not text.strip():
            return {}

        prompt = f"""
        Analyze the following text and extract facts, figures, dates, or statistics matching these target areas:
        {json.dumps(target_fields, indent=2)}
        
        Text content:
        {text}
        
        Return a JSON dictionary where the keys are the target fields, and the values are the extracted facts.
        If a field is not found in the text, set its value to null.
        """
        system_instruction = "You are a data extraction bot. Extract exact values, metrics, and figures into structured fields."
        try:
            extracted_data = self.llm_client.generate_json(prompt, system_instruction=system_instruction)
            return extracted_data
        except Exception as e:
            logger.error(f"Structured extractor failed: {e}")
            return {f: None for f in target_fields}

    # --- CORE WORKER EXECUTION LOOP ---

    def execute_subtask(self, job_id: str, subtask: dict) -> dict:
        """
        Executes a single subtask. Uses web search to gather results, fetches and summarizes pages,
        extracts structured data, and retrieves RAG files context if available.
        """
        title = subtask.get("title", "")
        description = subtask.get("description", "")
        queries = subtask.get("key_queries", [])
        data_points = subtask.get("target_data_points", [])
        index = subtask.get("index", 0)

        logger.info(f"=== Worker executing Subtask {index}: {title} ===")

        # 1. Search the web for all queries
        search_snippets = []
        urls_to_visit = []
        
        for q in queries:
            results = self.web_search(q, max_results=3)
            for r in results:
                search_snippets.append(f"Source: {r['url']}\nSnippet: {r['snippet']}\n")
                if r['url'] and r['url'] not in urls_to_visit:
                    urls_to_visit.append(r['url'])

        # 2. Retrieve local RAG document context if pipeline is active
        rag_context_str = ""
        rag_sources = []
        if self.rag_pipeline:
            # Query RAG using subtask description
            rag_results = self.rag_pipeline.retrieve_and_rerank(description, top_k=3, job_id=job_id)
            if rag_results:
                rag_context_str = "\n--- Local PDF/Document Retrieved Passages ---\n"
                for item in rag_results:
                    rag_context_str += f"Source Document: {item['filename']} (Relevance Score: {item['relevance_score']:.1f})\nText: {item['text']}\n\n"
                    rag_sources.append({
                        "url": f"file:///{item['filename']}",
                        "title": item['filename'],
                        "relevance_score": item['relevance_score']
                    })

        # 3. Visit and summarize the top 2 web URLs to get deep details
        detailed_summaries = []
        visited_web_sources = []
        
        # Limit to top 2 to avoid excessive API time and token limits
        for url in urls_to_visit[:2]:
            summary = self.webpage_summarizer(url, query_context=description)
            if not summary.startswith("[Error"):
                detailed_summaries.append(f"Detailed page summary for {url}:\n{summary}\n")
                visited_web_sources.append({
                    "url": url,
                    "title": url.split("//")[-1].split("/")[0], # default domain title
                    "relevance_score": 8.0 # default high score for visited pages
                })
            else:
                logger.warning(f"Skipping summary for {url} due to download error.")

        # 4. Consolidate raw content for analysis
        combined_research_content = "\n".join(search_snippets) + "\n" + "\n".join(detailed_summaries)
        if rag_context_str:
            combined_research_content += "\n" + rag_context_str

        # 5. Extract structured figures and data points
        extracted_facts = self.structured_extractor(combined_research_content, data_points)

        # 6. Draft the subtask answer using the LLM
        draft_prompt = f"""
        You are the Worker Agent for ResearchPilot.
        Draft a comprehensive, detailed factual answer for Subtask {index}: "{title}".
        
        Subtask Description:
        {description}
        
        Target Data Points to address:
        {json.dumps(data_points, indent=2)}
        
        Extracted Structured Facts to include:
        {json.dumps(extracted_facts, indent=2)}
        
        Here is the raw research information we gathered:
        {combined_research_content[:15000]}
        
        Draft a highly detailed, professional, structured answer.
        You must ground every assertion in a source from the raw research text. Include URL or document name citations in parentheses where appropriate.
        Do not hallucinate any figures or facts.
        """
        system_instruction = "You are a rigorous, highly-analytical research scholar. Formulate clean, detailed, well-cited answers."
        draft_answer = self.llm_client.generate_text(draft_prompt, system_instruction=system_instruction)

        # 7. Package and return the results
        all_sources = visited_web_sources + rag_sources
        # Add basic search URLs that weren't fully visited but provided snippet support
        for item in formatted_search_url_list(urls_to_visit, all_sources):
            all_sources.append(item)

        return {
            "subtask_index": index,
            "title": title,
            "description": description,
            "draft_answer": draft_answer,
            "structured_facts": extracted_facts,
            "sources": all_sources
        }

def formatted_search_url_list(urls_to_visit, visited_sources):
    """Identifies search URLs that were in the snippets but not fully scraped, to include in sources."""
    visited_urls = {s["url"] for s in visited_sources}
    unvisited = []
    for u in urls_to_visit:
        if u not in visited_urls:
            unvisited.append({
                "url": u,
                "title": u.split("//")[-1].split("/")[0],
                "relevance_score": 5.0 # moderate relevance for snippets
            })
    return unvisited[:5]
