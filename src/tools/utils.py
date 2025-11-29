"""
General helpers.
"""
import pandas as pd


def normalize(df: pd.DataFrame):
    df['value_norm'] = (df['value'] - df['value'].min()) / (df['value'].max() - df['value'].min())
    return df