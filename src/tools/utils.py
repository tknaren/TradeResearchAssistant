import pandas as pd

def to_dataframe(trades):
    if not trades:
        return pd.DataFrame()
    return pd.DataFrame(trades)
