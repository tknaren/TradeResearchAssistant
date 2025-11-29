"""
Analyser: anomaly detection and feature engineering
"""
import pandas as pd


class KPIAnalyser:
    def __init__(self, threshold: float = 0.01):
        self.threshold = threshold

    def detect_anomalies(self, df: pd.DataFrame):
        df = df.copy()
        if 'Close' in df.columns:
            df['pct_change'] = df['Close'].pct_change()
            df['anomaly'] = df['pct_change'].abs() > self.threshold
        else:
            if 'value' in df.columns:
                df['pct_change'] = df['value'].pct_change()
                df['anomaly'] = df['pct_change'].abs() > self.threshold
            else:
                df['pct_change'] = 0
                df['anomaly'] = False
        return df
