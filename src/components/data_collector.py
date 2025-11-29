import pandas as pd


class DataCollector:
    def __init__(self, source: str):
        self.source = source


    def load_data(self):
        return pd.read_csv(self.source)