from src.orchestrator.workflow import build_agent
import yaml

def test_build_agent_with_dict(tmp_path):
    cfg = {'source': 'data/sample_data.csv', 'threshold': 0.01}
    agent = build_agent(cfg)
    summary = agent.run()
    assert isinstance(summary, str)
