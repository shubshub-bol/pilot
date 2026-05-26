# ResearchPilot — Autonomous AI Research Agent

ResearchPilot is an autonomous AI agent designed to accept research topics, generate structured research plans, execute those plans dynamically through a multi-tool worker pipeline, critically review intermediate outputs, and compile highly grounded, sourced markdown reports.

ResearchPilot is fully compatible with the **Model Context Protocol (MCP)**, exposing its research capabilities as structured tools that other AI systems or clients can seamlessly call.

---

## 🛠 Architecture & Features

```
                   +----------------------------+
                   |  MCP Client / User Topic   |
                   +--------------+-------------+
                                  |
                                  v
                        +-------------------+
                        |    Job Manager    | <=========> [ SQLite DB ]
                        +---------+---------+            (Memory Layer)
                                  |
                                  v
                        +-------------------+
                        |   Planner Agent   | <---------> [ Long-term Memory ]
                        +---------+---------+
                                  |
                       (Iterative Subtasks)
                                  |
                                  v
                        +-------------------+             +--------------------+
                        |   Worker Agent    | <=========> |  RAG Web Pipeline  |
                        +---------+---------+             | - NumPy Cosine Sim |
                                  |                       | - LLM Re-ranking   |
            [Web Search] <--------+--------> [Summarizer] +--------------------+
                                  |
                                  v
                        +-------------------+
                        |   Critic Agent    | (Loop <= MAX_CRITIC_ITERATIONS)
                        +---------+---------+
                                  |
                             (Approved)
                                  |
                                  v
                        +-------------------+
                        | Report Synthesizer|
                        +-------------------+
```

### 1. The Core Agent Loop
* **Planner Agent (`planner.py`)**: Decomposes a research topic into progressive subtasks and search queries. It evaluates new findings mid-execution to dynamically adapt subsequent plans.
* **Worker Agent (`worker.py`)**: Executes subtasks with three built-in tools:
  * *Web Search*: Robust query client targeting DuckDuckGo (handles retries and backoff).
  * *Webpage Summarizer*: Fetches webpage content, extracts clean text with BeautifulSoup, and generates contextual summaries.
  * *Structured Data Extractor*: Parses unstructured text to extract key metrics, figures, and dates into JSON.
* **Critic Agent (`critic.py`)**: Reviews draft answers against strict verification criteria (factual consistency, coverage of targeted data points, and citation grounding). It provides feedback and instructions in a configurable revision loop.
* **Report Synthesizer (`synthesizer.py`)**: Integrates approved findings into a cohesive, publication-quality report with an Executive Summary, detailed analysis, and a structured bibliography.

### 2. Memory & RAG Layers
* **Short-Term Memory (`memory.py`)**: Persists session scratchpad data (intermediate plans, draft edits, and search history) to SQLite.
* **Long-Term Memory (`memory.py`)**: Persists completed topics and summary indexes. Enables cross-session semantic search to recall and build on prior research.
* **RAG Vector Database (`vector_store.py`)**: Custom-built sliding-window chunking engine utilizing **NumPy** for high-speed local cosine similarity math, with native support for PDF text extraction.
* **LLM-Based Re-ranking (`rag_pipeline.py`)**: Relevance filter that scores retrieved passages on a 0-10 scale using the LLM, discarding noise.

---

## 🚀 Step-by-Step Execution Guide (Any Device)

Follow these step-by-step instructions to set up, run, and verify **ResearchPilot** on any operating system (**Windows**, **macOS**, or **Linux**).

### Step 1: Open Terminal / PowerShell
*   **Windows**: Press `Win + R`, type `powershell`, and press Enter.
*   **macOS**: Press `Cmd + Space`, type `Terminal`, and press Enter.
*   **Linux**: Open your preferred terminal program (e.g. bash, zsh).

---

### Step 2: Navigate to the Project Folder
Use the `cd` command to enter the directory where the source code is located:
```bash
cd "/path/to/workspace/pilot"
```

---

### Step 3: Set Up a Virtual Environment (Recommended)
Creating a virtual environment guarantees that package dependencies do not conflict with other Python programs on your machine.

*   **macOS / Linux**:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```
*   **Windows (PowerShell)**:
    ```powershell
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    ```
*   **Windows (CMD)**:
    ```cmd
    python -m venv venv
    call venv\Scripts\activate.bat
    ```

---

### Step 4: Install Dependencies
Run `pip` to automatically download and install all required libraries (FastMCP, BeautifulSoup, DuckDuckGo-Search, NumPy, PyPDF, etc.):
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

### Step 5: Configure API Credentials (`.env`)
The repository includes a template `.env.example` file. Copy this file to create your local `.env` configuration:

*   **macOS / Linux**:
    ```bash
    cp .env.example .env
    ```
*   **Windows**:
    ```powershell
    copy .env.example .env
    ```

Open the newly created `.env` file in your preferred text editor (e.g., Notepad, VS Code, nano) and insert your API keys:

```ini
# Chat LLM (Groq is configured out-of-the-box for blazing-fast token performance!)
LLM_PROVIDER=openai
OPENAI_API_KEY=your_groq_api_key_here  # Insert your Groq key (begins with gsk_)
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_LLM_MODEL=llama-3.3-70b-versatile

# Vector Embeddings (Gemini embedding-001 has high free daily limits!)
GEMINI_API_KEY=your_gemini_api_key_here # Insert your Gemini key
GEMINI_EMBEDDING_MODEL=embedding-001
```

---

### Step 6: Verify and Run the System

#### 🔹 Action A: Run Isolated Unit Tests (No API Costs)
Verify that local character chunking boundaries, NumPy similarity calculations, and SQLite databases work correctly on your device:
```bash
python test_units.py
```
*(Expected Output: `Ran 4 tests in 0.14s - OK`)*

#### 🔹 Action B: Run a Live Single-Process Research Job
Test the entire end-to-end agentic loop (web search, BeautifulSoup scraping, Critic reviews, revisions, and synthesis) in a persistent thread:
```bash
python run_live_job.py
```
*(Expected Output: Live log lines showing Planner plan generation, web search scraping, Critic revision loops, and a final synthesized Markdown report printed directly in your console.)*

#### 🔹 Action C: Run the MCP Handshake Integration Test
Spawn the MCP server as a subprocess, complete the formal JSON-RPC stdio handshake, initiate a live research job, and poll for completion:
```bash
python test_client.py
```
*(Expected Output: Raw JSON-RPC `initialize`, `tools/list`, and `tools/call` packets demonstrating standard MCP compliance.)*

#### 🔹 Action D: Start the MCP Server stdio Interface
Expose ResearchPilot as an active stdio service to connect it to external desktop clients (like Claude Desktop or Cursor):
```bash
python mcp_server.py
```
*(Note: This keeps the standard input/output stream active, listening for JSON-RPC tool requests.)*

#### 🔹 Action E: Run the Evaluation Harness Suite
Run the 10 complex test topics through the automated QA harness measuring Factual Consistency and Subtask Coverage:
*   **Dry-Run Mock Mode (Fast / Free)**:
    ```bash
    python evaluate.py
    ```
*   **Live Evaluation Mode (Calls API & Search)**:
    ```bash
    python evaluate.py --live
    ```
    *(Both modes generate a comprehensive markdown report in `evaluation_results.md`.)*

---

## 📝 Self-Evaluation Writeup

### What Works Well
1. **Separation of Concerns**: Planner, Worker, Critic, Synthesizer, and memory models are fully modularized and decoupled. This allowed rapid writing of comprehensive unit tests with mocked interfaces.
2. **Async Job Pipeline**: Using background worker threads triggered by SQLite status changes prevents MCP server timeout crashes during extensive search procedures.
3. **Zero Native Vector Database Compilation Problems**: Leveraging numpy over float lists for cosine similarity provides lightweight, extremely robust semantic lookup without calling Rust/C++ compilation tools (a common issue on Windows ARM laptops).
4. **LLM-Based Re-ranking**: Rather than scoring passages via vector similarity alone, using the LLM to rate chunk relevance (0.0 to 10.0) filters out search snippets containing the query keywords but lacking real informational context.

### System Limitations & Failure Modes
1. **Search API Rate Limits**: Standard DuckDuckGo scrapers can occasionally return 403 Forbidden under rapid, parallel queries. The Worker implements exponential backoff and simplified query fallbacks to resolve this.
2. **Context Window Limitations**: Long RAG passages combined with extensive scraped webpage summaries can overflow LLM prompt limits. The system addresses this by capping text splits to 10k character boundaries and restricting visits to top 2 search URLs.

### Future Improvements
1. **Dynamic Rerunning on Failure**: If a search query yields no results, allow the worker to prompt the LLM to rewrite the query instead of using standard front-end truncation.
2. **Hierarchical Document Chunking**: Incorporate parent-child chunk relations inside SQLite to fetch surrounding contextual sentences for high-quality generation.
