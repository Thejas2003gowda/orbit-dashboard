# 🛰 Orbit Determination — AI Agent Dashboard

Team project for the RIT Graduate Showcase 2026, which our team won. I co-developed the orbit determination pipeline and built the Claude agent and this Streamlit app.

Claude acts as a ReAct agent, autonomously orchestrating the full orbit determination pipeline via tool calls. Every step is reasoned through by the LLM — it decides what to call, reads the results, interprets the physics, and drives the pipeline to completion.

## Architecture

```
app.py          — Streamlit UI + Claude agent loop (tool call orchestration)
pipeline.py     — All orbital mechanics (Gauss, DC+J2, RK4, animation)
requirements.txt
```

**What Claude does:**
- Receives the observation file metadata
- Calls `step1` → `step2` → `step3` → `step4` → `step5` → `step6` in sequence
- After each tool result, reasons about what the numbers mean physically
- Gives a final satellite classification (LEO? Sun-sync? ISS-like?)

**What the UI shows:**
- Claude's thinking streamed live as it runs
- Tool calls highlighted in green
- Tool results shown in purple
- 5 result tabs: Animation · Elements · Residuals · Sweep · Log

## Run Locally
```bash
pip install streamlit numpy matplotlib plotly anthropic
# Create .streamlit/secrets.toml with:
# ANTHROPIC_API_KEY = "sk-ant-..."
streamlit run app.py
```

Then upload an `.ini` observation file and click **Determine Orbit**.
