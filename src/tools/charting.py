"""
Chart generation tool.
"""
import matplotlib.pyplot as plt


class ChartTool:
    def plot_kpi(self, df, title="KPI Trend"):
        plt.figure(figsize=(10,5))
        plt.plot(df['timestamp'], df['value'])
        plt.title(title)
        plt.xlabel('Timestamp')
        plt.ylabel('Value')
        plt.grid(True)
        plt.show()