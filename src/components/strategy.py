"""
Simple strategy implementations for quick backtests.
"""
import pandas as pd


class BreakoutStrategy:
    """Entry when price closes above prior high; exit next candle."""

    def run(self, df: pd.DataFrame):
        df = df.copy()
        if 'High' not in df.columns or 'Close' not in df.columns:
            return [], []
        df['prev_high'] = df['High'].shift(1)
        df['signal'] = (df['Close'] > df['prev_high']).astype(int)

        trades = []
        capital = 10000.0
        equity = []

        for i in range(1, len(df)-1):
            row = df.iloc[i]
            if row['signal'] == 1:
                entry = row['Close']
                exit_price = df['Close'].iloc[i+1]
                pnl = exit_price - entry
                trades.append({'entry_time': row.name, 'entry': float(entry), 'exit_time': str(
                    df.index[i+1]), 'exit': float(exit_price), 'pnl': float(pnl)})
                capital += pnl
            equity.append(capital)

        return trades, equity
