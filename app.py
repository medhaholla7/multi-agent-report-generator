"""
Multi-Agent Business Report Generator
Give it a business goal in plain English. A team of specialised AI agents,
coordinated by LangGraph, work together to produce a finished report:

  Planner  -> decides what analysis is needed
  Data     -> queries the sales database (SQL)
  Chart    -> generates a visualisation
  Writer   -> writes the narrative analysis
  Assembler-> combines everything into a downloadable Markdown report

Stack (all free):
- Orchestration: LangGraph (multi-agent state graph)
- LLM: Google Gemini (free tier)
- Data: SQLite sales database
- Charts: matplotlib
- UI: Streamlit
"""

import os
import sqlite3
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI

DB_PATH = "sales.db"
CHART_PATH = "report_chart.png"
SCHEMA = "Table 'sales' columns: sale_date, region, product, sales_rep, units, revenue."


# ---------------------------------------------------------------------------
# Shared state passed between agents
# ---------------------------------------------------------------------------
class ReportState(TypedDict):
    goal: str          # the user's business request
    plan: str          # planner's analysis plan
    sql: str           # the query the data agent wrote
    data: str          # query results
    chart_made: bool   # did we produce a chart
    narrative: str     # writer's analysis
    report: str        # final assembled report


def get_llm(api_key):
    return ChatGoogleGenerativeAI(
        model="gemini-flash-latest", google_api_key=api_key, temperature=0
    )


def _ask(llm, prompt):
    content = llm.invoke(prompt).content
    if isinstance(content, list):
        content = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return content


# ---------------------------------------------------------------------------
# The agents (each is a node in the graph)
# ---------------------------------------------------------------------------
def planner_agent(state, llm):
    plan = _ask(llm, f"""You are a data analysis planner.
{SCHEMA}
The user's goal is: "{state['goal']}"
In 2-3 short sentences, describe what data to pull and what to analyse.
Be concrete and brief.""")
    return {"plan": plan}


def data_agent(state, llm):
    sql = _ask(llm, f"""You write SQLite queries.
{SCHEMA}
Goal: {state['goal']}
Plan: {state['plan']}
Write ONE SQLite SELECT query that returns the data needed. Output ONLY the SQL,
no markdown, no explanation.""").strip().strip("`").replace("sql\n", "")

    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(sql)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        conn.close()
        out = [", ".join(cols)] + [", ".join(str(x) for x in r) for r in rows[:30]]
        data = "\n".join(out)
    except Exception as e:
        data = f"Query failed: {e}"
    return {"sql": sql, "data": data}


def chart_agent(state, llm):
    """Ask the LLM to turn the data into chart values, then plot."""
    spec = _ask(llm, f"""Given this data:
{state['data']}

Return JSON for a bar chart with keys "labels" (list), "values" (list of numbers),
"title" (string). Output ONLY JSON, no markdown.""")
    try:
        spec = spec.strip().strip("`").replace("json\n", "")
        obj = json.loads(spec)
        plt.figure(figsize=(7, 4))
        plt.bar(obj["labels"], [float(v) for v in obj["values"]], color="#1f3864")
        plt.title(obj.get("title", "Analysis"))
        plt.tight_layout()
        plt.savefig(CHART_PATH, dpi=120)
        plt.close()
        return {"chart_made": True}
    except Exception:
        return {"chart_made": False}


def writer_agent(state, llm):
    narrative = _ask(llm, f"""You are a business analyst writing a report section.
Goal: {state['goal']}
Data:
{state['data']}

Write a clear, professional analysis (2-3 short paragraphs) with concrete
takeaways. No fluff.""")
    return {"narrative": narrative}


def assembler_agent(state, llm):
    report = f"""# Business Analysis Report

**Request:** {state['goal']}

## Approach
{state['plan']}

## Analysis
{state['narrative']}

## Data (query used)
```sql
{state['sql']}
```

{"_A chart was generated and is shown below the report._" if state['chart_made'] else ""}
"""
    return {"report": report}


# ---------------------------------------------------------------------------
# Build the multi-agent graph
# ---------------------------------------------------------------------------
def build_graph(api_key):
    llm = get_llm(api_key)
    g = StateGraph(ReportState)
    g.add_node("planner", lambda s: planner_agent(s, llm))
    g.add_node("data", lambda s: data_agent(s, llm))
    g.add_node("chart", lambda s: chart_agent(s, llm))
    g.add_node("writer", lambda s: writer_agent(s, llm))
    g.add_node("assembler", lambda s: assembler_agent(s, llm))

    g.add_edge(START, "planner")
    g.add_edge("planner", "data")
    g.add_edge("data", "chart")
    g.add_edge("data", "writer")
    g.add_edge("chart", "assembler")
    g.add_edge("writer", "assembler")
    g.add_edge("assembler", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Multi-Agent Report Generator", page_icon="🧠")
st.title("🧠 Multi-Agent Business Report Generator")
st.caption("A team of AI agents plans, queries, charts, and writes a full report.")


def get_secret_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return None

api_key = get_secret_key() or os.environ.get("GEMINI_API_KEY")

with st.sidebar:
    st.header("Setup")
    if not api_key:
        api_key = st.text_input("Gemini API key", type="password")
    st.markdown("Free key: [Google AI Studio](https://aistudio.google.com/apikey)")
    st.divider()
    st.markdown("**The agent team**")
    st.markdown("1. Planner\n2. Data (SQL)\n3. Chart\n4. Writer\n5. Assembler")
    st.divider()
    st.markdown("**Try:**")
    st.markdown("- Analyse revenue by region and recommend where to focus\n"
                "- Which products underperform and why\n"
                "- Summarise sales rep performance")

goal = st.text_input("What report do you want?",
                     placeholder="e.g. Analyse revenue by region and recommend where to focus")

if goal:
    if not api_key:
        st.error("Add your Gemini API key in the sidebar.")
    else:
        if os.path.exists(CHART_PATH):
            os.remove(CHART_PATH)
        with st.spinner("The agent team is working..."):
            graph = build_graph(api_key)
            try:
                result = graph.invoke({"goal": goal})
                report = result["report"]
            except Exception as e:
                report = f"Error: {e}"
        st.markdown(report)
        if os.path.exists(CHART_PATH):
            st.image(CHART_PATH)
        if not report.startswith("Error"):
            st.download_button("Download report (Markdown)", report,
                               file_name="business_report.md")
