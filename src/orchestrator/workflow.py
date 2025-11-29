import yaml
from src.components.data_collector import DataCollector
from src.components.analyser import KPIAnalyser
from src.components.strategy import BreakoutStrategy
from src.components.summarizer import KPISummarizer
from src.tools.charting import ChartTool
from src.orchestrator.agent import KPIAgent

def build_agent(config_path_or_dict):
    if isinstance(config_path_or_dict, str):
        config = yaml.safe_load(open(config_path_or_dict))
    else:
        config = config_path_or_dict

    collector = DataCollector(config.get('source', 'data/sample_data.csv'))
    analyser = KPIAnalyser(config.get('threshold', 0.01))
    strategy = BreakoutStrategy()
    summarizer = KPISummarizer(config.get('api_key'))
    tools = {'chart': ChartTool()}

    return KPIAgent(collector, analyser, strategy, summarizer, tools)
