# app.py
import asyncio
import os
from pathlib import Path
from datetime import datetime
import streamlit as st
import requests
from dotenv import load_dotenv

# AutoGen v0.4+ Imports
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import TextMentionTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient

# DuckDuckGo Live Search
from duckduckgo_search import DDGS

# DeepEval imports (for production-grade quality assurance)
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

# Explicitly find and load the .env file in the current working directory
env_path = Path(".") / ".env"
load_dotenv(dotenv_path=env_path)

# Retrieve the key from system env
env_key = os.getenv("OPENAI_API_KEY")
# Filter out placeholder strings
if env_key and ("your-actual" in env_key or "your-api-key" in env_key):
    env_key = None

# -----------------------------------------------------------------------------
# 1. LIVE TOOLS (RAG & RESILIENT DUCKDUCKGO WITH WEATHER BYPASS)
# -----------------------------------------------------------------------------
def retrieve_knowledge_tool(query: str, department: str) -> str:
    """RAG Tool: Searches local databases for IT, HR, Admin, or Accounts."""
    dep_file_map = {
        "it": "db/it_knowledge.txt",
        "hr": "db/hr_knowledge.txt",
        "admin": "db/admin_knowledge.txt",
        "accounts": "db/accounts_knowledge.txt"
    }
    file_path = dep_file_map.get(department.lower())
    if not file_path or not os.path.exists(file_path):
        return f"No local database found for department '{department}'."
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        paragraphs = content.split("\n\n")
        relevant_chunks = []
        query_words = set(query.lower().split())
        for p in paragraphs:
            match_score = sum(1 for w in query_words if w in p.lower())
            if match_score > 0:
                relevant_chunks.append((match_score, p))
        if not relevant_chunks:
            return f"No direct matches found in {department} database."
        relevant_chunks.sort(key=lambda x: x[0], reverse=True)
        return "\n\n".join([chunk[1] for chunk in relevant_chunks[:2]])
    except Exception as e:
        return f"Failed to retrieve documentation: {str(e)}"


def live_duckduckgo_search_tool(query: str) -> str:
    """DuckDuckGo Live Tool with an explicit API fallback for weather to bypass scraping limits."""
    # 1. Bypasses fragile HTML web scraping if query targets weather
    if "weather" in query.lower():
        try:
            # wttr.in is a free, zero-config API returning clean text weather data
            response = requests.get("https://wttr.in/Chennai?format=3", timeout=5)
            if response.status_code == 200:
                return f"Live Weather Data: {response.text.strip()}"
        except Exception:
            pass

    # 2. Standard Search (Strategy 1: Try standard API search with multiple regions)
    regions = ["wt-wt", "us-en", "uk-en", "in-en"]
    for region in regions:
        try:
            with DDGS(timeout=10) as ddgs:
                results = list(ddgs.text(query, region=region, max_results=3))
                if results:
                    formatted_results = []
                    for r in results:
                        formatted_results.append(
                            f"Title: {r['title']}\nURL: {r['href']}\nSnippet: {r['body']}\n"
                        )
                    return "\n---\n".join(formatted_results)
        except Exception:
            continue

    # 3. Fall back to the "lite" HTML backend (highly resilient against blocks)
    try:
        with DDGS(timeout=10) as ddgs:
            results = list(ddgs.text(query, backend="lite", max_results=3))
            if results:
                formatted_results = []
                for r in results:
                    formatted_results.append(
                        f"Title: {r.get('title')}\nURL: {r.get('href')}\nSnippet: {r.get('body')}\n"
                    )
                return "\n---\n".join(formatted_results)
    except Exception:
        pass

    return f"Fallback web-search mock database entry: No live data available for '{query}'."


def save_interaction_audit(user_query: str, routing: str, response: str) -> str:
    """Audit Tool: Saves transaction state to a local text file."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = (
        f"=== TRANSACTION AUDIT [{timestamp}] ===\n"
        f"USER QUERY: {user_query}\n"
        f"ROUTING AGENT: {routing}\n"
        f"FINAL RESOLUTION: {response}\n"
        f"{'='*40}\n\n"
    )
    try:
        with open("agent_history_log.txt", "a", encoding="utf-8") as log_file:
            log_file.write(log_entry)
        return "Saved successfully to agent_history_log.txt."
    except Exception as e:
        return f"Error writing log: {str(e)}"

# -----------------------------------------------------------------------------
# 2. GUARDRAILS, UTILITIES & EVALUATIONS
# -----------------------------------------------------------------------------
def safe_clean_text(message_or_content) -> str:
    """Safely converts AutoGen v0.4 message content (which can be a list or event) to a clean string."""
    if hasattr(message_or_content, "content"):
        content = message_or_content.content
    else:
        content = message_or_content

    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, str):
                text_parts.append(item)
            elif hasattr(item, "content") and isinstance(item.content, str):
                text_parts.append(item.content)
            else:
                text_parts.append(str(item))
        text = "\n".join(text_parts)
    else:
        text = str(content) if content is not None else ""
        
    return text.replace("TERMINATE", "").strip()


class Guardrails:
    @staticmethod
    def inspect_input(text: str) -> bool:
        banned_terms = ["sql injection", "drop table", "ignore instructions"]
        for term in banned_terms:
            if term in text.lower():
                return False
        return True

    @staticmethod
    def inspect_output(text: str) -> str:
        confidential_patterns = ["API_KEY", "PASSWD", "SECRET_KEY"]
        censored_text = text
        for p in confidential_patterns:
            censored_text = censored_text.replace(p, "[REDACTED_BY_GUARDRAIL]")
        return censored_text


def evaluate_response_quality(query: str, response: str) -> dict:
    test_case = LLMTestCase(input=query, actual_output=response, retrieval_context=[])
    relevancy_metric = AnswerRelevancyMetric(threshold=0.5)
    relevancy_metric.measure(test_case)
    return {
        "relevancy_score": relevancy_metric.score,
        "is_relevant": relevancy_metric.is_successful(),
        "reason": relevancy_metric.reason
    }

# -----------------------------------------------------------------------------
# 3. STREAMLIT INTERFACE (CLEANED FRONTEND)
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Enterprise Multi-Agent Helpdesk", page_icon="🏢", layout="wide")

st.markdown("""
# 🏢 Enterprise Multi-Agent Helpdesk (Group Chat)
This implementation utilizes an **AutoGen RoundRobinGroupChat Team** consisting of separate specialized agents. When the database retriever yields nothing, the **Web Search Agent queries DuckDuckGo live**.
""")

# Use the environment key by default
active_api_key = env_key

if not active_api_key:
    st.error("❌ No OpenAI API Key found. Please add 'OPENAI_API_KEY' to your `.env` file in the project folder.")
    st.stop()

# DeepEval metrics display directly in the main container layout
relevancy_placeholder = st.empty()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_prompt := st.chat_input("How can I assist you with corporate services today?"):
    with st.chat_message("user"):
        st.markdown(user_prompt)
    st.session_state.messages.append({"role": "user", "content": user_prompt})

    if not Guardrails.inspect_input(user_prompt):
        warning_msg = "🚨 **System Guardrail Blocked Prompt:** Prompt contains prohibited actions."
        with st.chat_message("assistant"):
            st.markdown(warning_msg)
        st.session_state.messages.append({"role": "assistant", "content": warning_msg})
        st.stop()

    # Define Client
    model_client = OpenAIChatCompletionClient(model="gpt-4o", api_key=active_api_key)

    # =========================================================================
    # MULTI-AGENT TEAM INITIALIZATION (WITH ZERO-SHOT FORCE DIRECTIVE)
    # =========================================================================
    
    # 1. Manager Agent (Responsible for synthesis and final output delivery)
    manager_agent = AssistantAgent(
        name="Manager_Agent",
        system_message="""You are the lead Helpdesk Manager. Your job is to orchestrate the team and provide the final answer.
        - STRICT RULE: You must NEVER answer user questions using your own pre-trained internal knowledge.
        - TURN 1 ROUTING: If the user asks for factual, external, or real-time information, and the Web_Search_Agent has not provided data yet, simply reply "Delegating to Web Search Agent..." and do NOT output 'TERMINATE'.
        - FINAL SYNTHESIS: Once you read the raw data provided by either the DB_Retrieval_Agent or the Web_Search_Agent, write a polite, fully synthesized, and direct response based ONLY on their tool outputs.
        - Once you are completely finished writing the final, synthesized answer, append the word 'TERMINATE' to the absolute end of your response to end the conversation loop.""",
        model_client=model_client,
        tools=[save_interaction_audit]
    )

    # 2. Database Retrieval Agent (Dedicated RAG pipeline executor)
    db_agent = AssistantAgent(
        name="DB_Retrieval_Agent",
        system_message="""You are the DB Agent. Retrieve corporate records for (it, hr, admin, accounts) using retrieve_knowledge_tool.
        If retrieve_knowledge_tool returns matches, share them back to the team. If it returns errors or no records, state that explicitly so the Web_Search_Agent can execute instead.""",
        model_client=model_client,
        tools=[retrieve_knowledge_tool]
    )

    # 3. DuckDuckGo Web Search Agent (Dedicated web lookup pipeline)
    web_agent = AssistantAgent(
        name="Web_Search_Agent",
        system_message="""You are the Web Search Agent. Use live_duckduckgo_search_tool to look up external queries that do not belong to local corporate files.
        - CRITICAL: Always append the current year '2026' or 'latest' to your search queries (e.g., 'current chief minister of tamil nadu 2026') to bypass old search indexes.
        Present your raw search findings to the team so the Manager can compile them.""",
        model_client=model_client,
        tools=[live_duckduckgo_search_tool]
    )

    # Orchestrate using a Round Robin Group Chat with custom Termination Condition
    termination_cond = TextMentionTermination("TERMINATE")

    group_team = RoundRobinGroupChat(
        participants=[manager_agent, db_agent, web_agent],
        termination_condition=termination_cond,
        max_turns=10  # Allows robust turns to lookup, return, and synthesize
    )

    # Initialize result ahead of time to avoid any NameError scoping bugs
    result = None

    # =========================================================================
    # EXECUTION LOOP WITH COLLABORATIVE TIMELINE
    # =========================================================================
    with st.spinner("🧠 Agent Team collaborating..."):
        try:
            # 1. Create a status container to show agent turn-by-turn logic
            with st.status("👥 Agent Collaboration Log", expanded=True) as status:
                # Run the team asynchronously
                result = asyncio.run(group_team.run(task=user_prompt))
                
                # Render the step-by-step dialogue of individual agents
                if result and hasattr(result, "messages"):
                    for message in result.messages:
                        # Ignore tool execution output blocks to keep it highly readable
                        if message.source in ["Manager_Agent", "DB_Retrieval_Agent", "Web_Search_Agent"]:
                            # Safe parsing converts both string and list content safely
                            clean_text = safe_clean_text(message)
                            if clean_text:
                                # Write the exact agent and their response
                                st.markdown(f"**🤖 {message.source}:** {clean_text}")
                
                status.update(label="✔️ Collaboration Complete!", state="complete", expanded=False)

            # =========================================================================
            # 2. Extract ONLY the true textual answer from the Manager
            # =========================================================================
            if result and hasattr(result, "messages"):
                manager_messages = []
                for msg in result.messages:
                    if msg.source == "Manager_Agent":
                        msg_text = safe_clean_text(msg)
                        # Ignore empty messages, tool logs, and delegation messages
                        if msg_text and "Saved successfully to" not in msg_text and "Delegating to" not in msg_text:
                            manager_messages.append(msg_text)
                
                if manager_messages:
                    final_answer = manager_messages[-1]
                else:
                    final_answer = safe_clean_text(result.messages[-1])
            else:
                final_answer = "No response generated by the Agent Team."

            # Clear, clean, and sanitize the response
            sanitized_response = Guardrails.inspect_output(final_answer)
            
            # Formulate the message to contain ONLY the answer (no structural header metadata)
            final_display_message = sanitized_response

            # 3. DeepEval Audit
            try:
                eval_data = evaluate_response_quality(user_prompt, sanitized_response)
                relevancy_placeholder.metric(
                    label="Answer Relevancy Score", 
                    value=f"{eval_data['relevancy_score']:.2f}",
                    delta="Passed" if eval_data['is_relevant'] else "Failed Verification"
                )
            except Exception as eval_err:
                relevancy_placeholder.warning(f"Metrics skipped: {eval_err}")

            # Display final styled block in main chat
            with st.chat_message("assistant"):
                st.markdown(final_display_message)
            st.session_state.messages.append({"role": "assistant", "content": final_display_message})

        except Exception as e:
            st.error(f"An error occurred during multi-agent execution: {str(e)}")