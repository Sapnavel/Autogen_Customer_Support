# Enterprise Multi-Agent Helpdesk

A robust, multi-agent helpdesk system built with AutoGen and Streamlit. The system leverages specialized agents for database retrieval and real-time web search to provide accurate, corporate-grade assistance.

## Features
- **Round-Robin Group Chat**: Coordinates between Manager, Database, and Web Search agents.
- **Resilient Web Search**: Uses `duckduckgo-search` with automatic fallbacks to handle rate limits and scrapers.
- **DeepEval Integration**: Monitors response relevancy metrics in real-time.
- **Guardrails**: Integrated input/output filtering for safe operations.

### Project Structure

a-pp.py: Main Streamlit application and agent definitions.
-requirements.txt: Project dependencies.
-db/: Directory for local knowledge base files (it_knowledge.txt, hr_knowledge.txt, etc.).
-agent_history_log.txt: Audit logs for all interactions.