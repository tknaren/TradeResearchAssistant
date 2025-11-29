"""
Trade Research Assistant - Main Application
Enhanced multi-agent trading research system.
"""
import os
import logging
from typing import Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_app(api_key: Optional[str] = None):
    """Create and configure the Trade Research Assistant application."""
    from src.core.orchestrator import AgentOrchestrator
    
    # Get API key from parameter or environment
    api_key = api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    
    if not api_key:
        raise ValueError(
            "API key required. Set GOOGLE_API_KEY or GEMINI_API_KEY environment variable, "
            "or pass api_key parameter."
        )
    
    # Create orchestrator with all agents
    orchestrator = AgentOrchestrator(
        api_key=api_key,
        max_parallel_workers=4,
        enable_memory=True
    )
    
    logger.info("Trade Research Assistant initialized")
    return orchestrator


def run_cli():
    """Run the CLI interface."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Trade Research Assistant")
    parser.add_argument("--api-key", help="Google/Gemini API key")
    parser.add_argument("--query", "-q", help="Trading research query")
    parser.add_argument("--ticker", "-t", help="Stock ticker symbol")
    parser.add_argument("--strategy", "-s", choices=["breakout", "rsi", "ma_crossover"],
                       default="breakout", help="Trading strategy")
    parser.add_argument("--period", "-p", default="30d", help="Data period (e.g., 30d, 3mo)")
    parser.add_argument("--compare", action="store_true", help="Compare all strategies")
    parser.add_argument("--evaluate", action="store_true", help="Run agent evaluation")
    parser.add_argument("--metrics", action="store_true", help="Show system metrics")
    
    args = parser.parse_args()
    
    try:
        app = create_app(args.api_key)
        
        if args.evaluate:
            from src.core.evaluation import AgentEvaluator
            evaluator = AgentEvaluator()
            reports = evaluator.evaluate_all(app)
            print("\n=== Evaluation Results ===")
            for agent_name, report in reports.items():
                print(f"\n{agent_name}: {report.summary['passed']}/{report.summary['total_cases']} passed")
            return
        
        if args.metrics:
            metrics = app.get_metrics_summary()
            print("\n=== System Metrics ===")
            print(f"Agents: {list(metrics['agents'].keys())}")
            print(f"Tools: {list(metrics['tools'].keys())}")
            if metrics['sessions']:
                print(f"Sessions: {metrics['sessions']['total_sessions']}")
            if metrics['memory']:
                print(f"Memory entries: {metrics['memory']['total_entries']}")
            return
        
        if args.compare and args.ticker:
            print(f"\n=== Comparing strategies for {args.ticker} ===")
            result = app.run_parallel_comparison(
                ticker=args.ticker,
                strategies=["breakout", "rsi", "ma_crossover"],
                period=args.period
            )
            if result["status"] == "success":
                print(f"\nBest strategy: {result['best_strategy']}")
                print("\nComparison:")
                for item in result["comparison"]:
                    print(f"  {item['strategy']}: {item['return_pct']:.2f}% return, {item['win_rate']:.1f}% win rate")
            return
        
        if args.query:
            print(f"\n=== Processing query ===")
            result = app.run_trading_research(args.query)
            
            if result["status"] == "success":
                report = result["report"]
                print(f"\n{report.get('report_markdown', 'No report generated')}")
            else:
                print(f"\nError: {result.get('error', 'Unknown error')}")
            return
        
        if args.ticker:
            query = f"Backtest {args.strategy} strategy on {args.ticker} for {args.period}"
            print(f"\n=== Running: {query} ===")
            result = app.run_trading_research(query)
            
            if result["status"] == "success":
                report = result["report"]
                print(f"\n{report.get('report_markdown', 'No report generated')}")
            else:
                print(f"\nError: {result.get('error', 'Unknown error')}")
            return
        
        # Interactive mode
        print("\n=== Trade Research Assistant ===")
        print("Enter your trading research queries (type 'quit' to exit)")
        print("Example: Backtest RSI strategy on AAPL for last 3 months\n")
        
        while True:
            query = input("Query> ").strip()
            if query.lower() in ['quit', 'exit', 'q']:
                break
            if not query:
                continue
            
            result = app.run_trading_research(query)
            
            if result["status"] == "success":
                report = result["report"]
                print(f"\n{report.get('report_markdown', 'No report generated')}\n")
            else:
                print(f"\nError: {result.get('error', 'Unknown error')}\n")
        
    except Exception as e:
        logger.error(f"Application error: {e}")
        print(f"Error: {e}")
        return 1
    
    return 0


# Web application using ADK (if available)
try:
    from adk import ADK, Page
    from adk.ui import Column, Text, Button, TextInput, CodeBlock, Dropdown
    
    app_web = ADK()
    _orchestrator = None
    _result_text = {"content": ""}
    
    @app_web.route("/")
    def index():
        global _orchestrator, _result_text
        
        def on_run(query_input, ticker_input, strategy_select, period_input):
            global _orchestrator, _result_text
            
            api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
            if not api_key:
                _result_text["content"] = "Error: Set GOOGLE_API_KEY environment variable"
                return _result_text["content"]
            
            if _orchestrator is None:
                _orchestrator = create_app(api_key)
            
            query = query_input or f"Backtest {strategy_select} strategy on {ticker_input} for {period_input}"
            
            result = _orchestrator.run_trading_research(query)
            
            if result["status"] == "success":
                _result_text["content"] = result["report"].get("report_markdown", "No report")
            else:
                _result_text["content"] = f"Error: {result.get('error', 'Unknown')}"
            
            return _result_text["content"]
        
        return Page(Column(
            Text("# 📊 Trade Research Assistant"),
            Text("AI-powered trading research and backtesting"),
            Text("---"),
            TextInput(label="Custom Query (optional)", id="query_input"),
            TextInput(label="Ticker Symbol", id="ticker_input", value="AAPL"),
            Dropdown(
                label="Strategy",
                id="strategy_select",
                options=["breakout", "rsi", "ma_crossover"],
                value="breakout"
            ),
            TextInput(label="Period", id="period_input", value="30d"),
            Button("Run Analysis", on_click=lambda _: on_run(
                _.get("query_input", ""),
                _.get("ticker_input", "AAPL"),
                _.get("strategy_select", "breakout"),
                _.get("period_input", "30d")
            )),
            Text("---"),
            Text("### Results"),
            CodeBlock(lambda: _result_text["content"])
        ))
    
    def run_web():
        app_web.run()
        
except ImportError:
    # ADK not available
    def run_web():
        print("ADK not installed. Use CLI mode or install ADK.")
        run_cli()


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        sys.exit(run_cli())
    else:
        # Default to CLI in interactive mode
        run_cli()
