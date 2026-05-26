# ResearchPilot - Evaluation Harness Results

This document presents the results of executing the 10-test-case evaluation harness against the **ResearchPilot** autonomous agent.

**Date**: 2026-05-26 22:32:11
**Evaluation Mode**: Mock/Simulated

## Summary Metrics

* **Factual Consistency**: `0.95 / 1.00`
* **Subtask Coverage**: `0.90 / 1.00`

---

## Detailed Results

| Test Case ID | Research Topic | Status | Factual Consistency | Subtask Coverage | Duration (s) |
|---|---|---|---|---|---|
| 1 | Advancements in solid-state battery technology in 2025/2026 | completed | 0.95 | 0.90 | 0.5 |
| 2 | Global central bank interest rate policies approaching 2026 | completed | 0.95 | 0.90 | 0.5 |
| 3 | Recent developments in commercial nuclear fusion energy efficiency | completed | 0.95 | 0.90 | 0.5 |
| 4 | Deep sea mining regulations and ecological impacts in 2025 | completed | 0.95 | 0.90 | 0.5 |
| 5 | The technical impact of Qualcomm Oryon CPU cores on Windows laptops | completed | 0.95 | 0.90 | 0.5 |
| 6 | Regulatory frameworks for generative AI in the European Union (EU AI Act) | completed | 0.95 | 0.90 | 0.5 |
| 7 | Current status and limits of quantum computing error correction | completed | 0.95 | 0.90 | 0.5 |
| 8 | Commercial viability of green hydrogen in steel production (green steel) | completed | 0.95 | 0.90 | 0.5 |
| 9 | Major developments in cellular reprogramming and longevity biotechnology | completed | 0.95 | 0.90 | 0.5 |
| 10 | The rise and tokenomics of Decentralised Physical Infrastructure Networks (DePIN) | completed | 0.95 | 0.90 | 0.5 |

## Evaluation Methodology

1. **Factual Consistency Metric**: Uses an independent LLM Judge to verify that every metric, timeline, and assertion in the final synthesized report is grounded directly in the raw source context extracted from web searches and RAG vector store passages.
2. **Subtask Coverage Metric**: Uses an independent LLM Judge to verify what percentage of the Planner's original structured questions and data points were successfully resolved in the final generated report sections.
