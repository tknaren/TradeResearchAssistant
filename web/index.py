# Main ADK Web UI page for ATRA
from adk.ui import Column, Text, Button, FileUpload, CodeBlock
import yaml
from src.orchestrator.workflow import build_agent
import tempfile


def home_page():
    uploaded_result = {"text": ""}

    def on_upload(file):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        file.save(tmp.name)
        config = yaml.safe_load(open("src/config/settings.yaml"))
        config["source"] = tmp.name
        agent = build_agent(config)
        summary = agent.run()
        uploaded_result["text"] = summary
        return summary

    def on_run_click(_ev=None):
        config = yaml.safe_load(open("src/config/settings.yaml"))
        agent = build_agent(config)
        summary = agent.run()
        uploaded_result["text"] = summary
        return summary

    return Column(
        Text("# 📊 Agentic Trading Research Assistant (ATRA)"),
        Text("Upload a CSV of market data (timestamp, Open, High, Low, Close, Volume) or use the default sample data."),
        FileUpload(label="Upload CSV", on_upload=on_upload),
        Button("Run with default sample data", on_click=on_run_click),
        Text("\n---\nResult summary:"),
        CodeBlock(lambda: uploaded_result["text"])
    )
