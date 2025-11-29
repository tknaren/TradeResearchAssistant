import pandas as pd


class KPIAnalyser:
    def __init__(self, threshold: float = 0.05):
        self.threshold = threshold


    def detect_anomalies(self, df: pd.DataFrame):
        df['pct_change'] = df['value'].pct_change()
        df['anomaly'] = df['pct_change'].abs() > self.threshold
        return df