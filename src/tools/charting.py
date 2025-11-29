import matplotlib.pyplot as plt

class ChartTool:
    def plot_equity_curve(self, equity, title="Equity Curve"):
        plt.figure(figsize=(10,4))
        plt.plot(equity)
        plt.title(title)
        plt.xlabel('Trade Index')
        plt.ylabel('Capital')
        plt.grid(True)
        plt.show()

    def plot_price_with_signals(self, df, signals_col='signal'):
        plt.figure(figsize=(12,5))
        if 'Close' in df.columns:
            plt.plot(df.index, df['Close'], label='Close')
        if signals_col in df.columns:
            sigs = df[df[signals_col]==1]
            plt.scatter(sigs.index, sigs['Close'], marker='^', label='Entry', zorder=5)
        plt.legend()
        plt.grid(True)
        plt.show()
