"""
Orchestrator workflow logic.
"""


def build_agent(config):
    from src.components.data_collector import DataCollector
    from src.components.analyser import KPIAnalyser
    from src.components.summarizer import KPISummarizer
    from src.tools.charting import ChartTool

    collector = DataCollector(config['source'])
    analyser = KPIAnalyser(config['threshold'])
    summarizer = KPISummarizer(config['api_key'])

    tools = {
    'chart': ChartTool(),
    }

    from src.orchestrator.agent import KPIAgent
    return KPIAgent(collector, analyser, summarizer, tools)