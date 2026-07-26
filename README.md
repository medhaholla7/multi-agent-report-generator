# Multi-Agent Business Report Generator

Give it a business goal in plain English, and a team of specialised AI agents, coordinated with **LangGraph**, work together to produce a finished analytical report with a chart.

This goes beyond a single chatbot or single-tool agent: it is a **multi-agent system** where each agent has a distinct role and they pass work down a shared state graph, the pattern behind real GenAI business solutions.

## The agent team

```
        ┌── Planner   decides what analysis is needed
        │
Goal ───┼── Data      writes SQL and queries the sales database
        │
        ├── Chart     turns the results into a visualisation
        │
        ├── Writer    writes the narrative business analysis
        │
        └── Assembler combines everything into a downloadable report
```

The Planner runs first, the Data agent queries, then the Chart and Writer agents run on that data, and the Assembler merges their outputs into one report.

## Example goals

- "Analyse revenue by region and recommend where to focus"
- "Which products underperform and why"
- "Summarise sales rep performance"

## Stack (all free)

- **Orchestration:** LangGraph (multi-agent state graph)
- **LLM:** Google Gemini (free tier)
- **Data:** SQLite sales database (2,000 sample records)
- **Charts:** matplotlib
- **UI:** Streamlit

## Setup

```bash
pip install -r requirements.txt
```

Get a free Gemini API key at https://aistudio.google.com/apikey

```bash
export GEMINI_API_KEY=your_key_here   # or paste it in the app sidebar
streamlit run app.py
```

Enter a business goal, and the agent team produces a report you can read on screen and download as Markdown.

## Why multi-agent

A single LLM call struggles to plan, query, visualise, and write all at once. Splitting the work across specialised agents, each with a focused prompt and role, produces more reliable, higher-quality output, and mirrors how real GenAI solutions are architected as coordinated components rather than one monolithic prompt.

## Possible extensions

- Export the report as PDF or PowerPoint (python-pptx)
- Add a reviewer agent that critiques and refines the draft
- Let the Data agent retry and self-correct failed SQL
- Support multiple data sources (documents + database)
