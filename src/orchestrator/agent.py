from src.tools.utils import to_dataframe


class KPIAgent:
    def __init__(self, collector, analyser, strategy, summarizer, tools):
        self.collector = collector
        self.analyser = analyser
        self.strategy = strategy
        self.summarizer = summarizer
        self.tools = tools

    def run(self):
        df = self.collector.load_data()
        df = self.analyser.detect_anomalies(df)

        trades, equity = self.strategy.run(df)

        summary_insights = f"Executed strategy. Trades: {len(trades)}. Total PnL: {sum(t['pnl'] for t in trades) if trades else 0:.2f}"
        summary = self.summarizer.summarize(summary_insights)

        # optional plotting
        if 'chart' in self.tools:
            try:
                self.tools['chart'].plot_price_with_signals(df)
                self.tools['chart'].plot_equity_curve(equity)
            except Exception:
                pass

        # export trades as DataFrame
        try:
            from src.tools.utils import to_dataframe
            trade_df = to_dataframe(trades)
            trade_df.to_csv('trades.csv', index=False)
        except Exception:
            pass

        return summary
