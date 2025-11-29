"""
KPI Agent that coordinates all components.
"""


class KPIAgent:
    def __init__(self, collector, analyser, summarizer, tools):
        self.collector = collector
        self.analyser = analyser
        self.summarizer = summarizer
        self.tools = tools


    def run(self):
        df = self.collector.load_data()
        df = self.analyser.detect_anomalies(df)
        self.tools['chart'].plot_kpi(df)

        anomalies = df[df['anomaly']]
        insights = f"Detected {len(anomalies)} anomalies."

        summary = self.summarizer.summarize(insights)
        return summary