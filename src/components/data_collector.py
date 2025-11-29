"""
Fetches market data (yfinance) or loads CSV and performs cleaning.
"""
import pandas as pd
import os


class DataCollector:
    def __init__(self, source: str):
        self.source = source

    def load_data(self):
        if os.path.exists(self.source):
            df = pd.read_csv(self.source)
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df = df.sort_values('timestamp').set_index('timestamp')
            elif 'Datetime' in df.columns:
                df['timestamp'] = pd.to_datetime(df['Datetime'])
                df = df.sort_values('timestamp').set_index('timestamp')
            else:
                df.index = pd.to_datetime(df.index)
            return df
        else:
            import yfinance as yf
            df = yf.download(tickers=self.source, period='30d', interval='15m')
            df = df.dropna()
            return df
