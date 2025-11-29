import os
import pandas as pd
from src.components.data_collector import DataCollector
from src.components.analyser import KPIAnalyser
from src.components.strategy import BreakoutStrategy

def test_data_collector_csv(tmp_path):
    csv = tmp_path / "s.csv"
    csv.write_text("timestamp,Open,High,Low,Close,Volume\n2025-11-01 09:15:00,1,2,0.5,1.5,100\n")
    dc = DataCollector(str(csv))
    df = dc.load_data()
    assert not df.empty
    assert 'Close' in df.columns

def test_analyser_detects_change():
    df = pd.DataFrame({'Close':[1,2,2.1,2.2]}, index=pd.date_range('2025-01-01', periods=4))
    an = KPIAnalyser(threshold=0.01)
    out = an.detect_anomalies(df)
    assert 'anomaly' in out.columns

def test_strategy_runs_no_errors():
    df = pd.DataFrame({
        'High':[1,1.5,2,2.5],
        'Close':[0.9,1.6,1.9,2.6]
    }, index=pd.date_range('2025-01-01', periods=4))
    strat = BreakoutStrategy()
    trades, equity = strat.run(df)
    assert isinstance(trades, list)
    assert isinstance(equity, list)
