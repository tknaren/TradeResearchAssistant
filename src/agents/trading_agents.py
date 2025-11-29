"""
LLM-Powered Trading Agents.
Implements the 4-agent architecture: Planner, Data, Strategy, Report.
Each agent uses LLM for reasoning and decision-making.
"""
import json
import logging
from typing import Any, Dict, List, Optional
from dataclasses import dataclass

from src.agents.base import BaseAgent, AgentMessage, ToolDefinition
from src.core.tools import ToolRegistry

logger = logging.getLogger(__name__)


class PlannerAgent(BaseAgent):
    """
    Planner Agent: Interprets user queries and creates execution plans.
    Uses LLM to understand natural language and extract trading parameters.
    """
    
    def __init__(self, api_key: str, **kwargs):
        system_prompt = """You are a Trading Research Planner Agent. Your role is to:
1. Understand the user's trading research request
2. Extract key parameters: ticker symbol, strategy, timeframe, period
3. Create a structured execution plan for other agents

When analyzing a request, identify:
- TICKER: Stock symbol (e.g., AAPL, GOOGL, MSFT)
- STRATEGY: Trading strategy (breakout, rsi, ma_crossover)
- PERIOD: Historical data period (e.g., 30d, 3mo, 1y)
- INTERVAL: Data interval (e.g., 1d, 1h, 15m)
- INDICATORS: Technical indicators needed (SMA, RSI, MACD, etc.)

Respond with a JSON execution plan. Example:
{
    "understood_request": "User wants to backtest breakout strategy on AAPL",
    "ticker": "AAPL",
    "strategy": "breakout",
    "period": "30d",
    "interval": "1d",
    "indicators": ["SMA_20", "ATR"],
    "strategy_params": {"lookback": 20},
    "steps": [
        {"agent": "data", "action": "fetch_data"},
        {"agent": "data", "action": "calculate_indicators"},
        {"agent": "strategy", "action": "run_backtest"},
        {"agent": "report", "action": "generate_report"}
    ]
}

If the request is unclear, ask for clarification in the "clarification_needed" field.
Always respond with valid JSON only."""

        super().__init__(
            name="planner",
            api_key=api_key,
            system_prompt=system_prompt,
            **kwargs
        )
    
    def process(self, input_data: Any) -> Dict:
        """Process user query and create execution plan."""
        query = input_data if isinstance(input_data, str) else input_data.get("query", "")
        
        self.logger.info(f"Planning for query: {query[:100]}...")
        
        prompt = f"""Analyze this trading research request and create an execution plan:

User Request: {query}

Respond with a JSON execution plan."""

        try:
            response = self.call_llm(prompt)
            
            # Parse JSON from response
            # Handle cases where LLM wraps JSON in markdown code blocks
            response_clean = response.strip()
            if response_clean.startswith("```"):
                lines = response_clean.split("\n")
                response_clean = "\n".join(lines[1:-1])
            
            plan = json.loads(response_clean)
            plan["status"] = "success"
            plan["raw_query"] = query
            
            self.logger.info(f"Created plan for ticker: {plan.get('ticker', 'unknown')}")
            return plan
            
        except json.JSONDecodeError as e:
            self.logger.warning(f"Failed to parse LLM response as JSON: {e}")
            # Return a default plan with the raw response
            return {
                "status": "partial",
                "raw_response": response,
                "raw_query": query,
                "error": "Could not parse structured plan"
            }
        except Exception as e:
            self.logger.error(f"Planning failed: {e}")
            return {
                "status": "error",
                "error": str(e),
                "raw_query": query
            }


class DataAgent(BaseAgent):
    """
    Data Agent: Fetches and processes market data.
    Uses LLM for data quality assessment and anomaly detection.
    """
    
    def __init__(self, api_key: str, tool_registry: ToolRegistry, **kwargs):
        system_prompt = """You are a Trading Data Agent. Your role is to:
1. Fetch market data for requested tickers
2. Validate data quality and completeness
3. Calculate requested technical indicators
4. Report any data anomalies or issues

You have access to tools for fetching data and calculating indicators.
Always validate the data before passing it to the next agent.

Report data quality issues like:
- Missing data points
- Unusual price gaps
- Volume anomalies
- Insufficient historical data"""

        super().__init__(
            name="data",
            api_key=api_key,
            system_prompt=system_prompt,
            **kwargs
        )
        self.tool_registry = tool_registry
    
    def process(self, input_data: Dict) -> Dict:
        """Fetch and process market data based on plan."""
        ticker = input_data.get("ticker", "AAPL")
        period = input_data.get("period", "30d")
        interval = input_data.get("interval", "1d")
        indicators = input_data.get("indicators", [])
        
        self.logger.info(f"Fetching data for {ticker} ({period}, {interval})")
        
        # Step 1: Fetch market data
        data = self.tool_registry.execute(
            "fetch_market_data",
            ticker=ticker,
            period=period,
            interval=interval
        )
        
        if not data.get("success"):
            return {
                "status": "error",
                "error": data.get("error", "Failed to fetch data"),
                "ticker": ticker
            }
        
        # Step 2: Calculate indicators if requested
        if indicators:
            indicator_result = self.tool_registry.execute(
                "calculate_indicators",
                data=data,
                indicators=indicators
            )
            if indicator_result.get("success"):
                data["indicators"] = indicator_result.get("indicators", {})
                data["_dataframe"] = indicator_result.get("_dataframe", data.get("_dataframe"))
        
        # Step 3: Use LLM to assess data quality
        quality_prompt = f"""Assess the quality of this market data:

Ticker: {ticker}
Period: {period}
Interval: {interval}
Data Points: {data.get('rows', 0)}
Date Range: {data.get('start_date')} to {data.get('end_date')}
Latest Close: {data.get('latest_close')}
Indicators Calculated: {list(data.get('indicators', {}).keys())}

Provide a brief quality assessment in JSON format:
{{"quality_score": 1-10, "issues": [], "recommendation": "proceed/warning/stop"}}"""

        try:
            quality_response = self.call_llm(quality_prompt)
            quality_clean = quality_response.strip()
            if quality_clean.startswith("```"):
                lines = quality_clean.split("\n")
                quality_clean = "\n".join(lines[1:-1])
            quality = json.loads(quality_clean)
            data["quality_assessment"] = quality
        except:
            data["quality_assessment"] = {"quality_score": 7, "issues": [], "recommendation": "proceed"}
        
        data["status"] = "success"
        return data


class StrategyAgent(BaseAgent):
    """
    Strategy Agent: Executes trading strategies and generates signals.
    Uses LLM for strategy selection and parameter optimization suggestions.
    """
    
    def __init__(self, api_key: str, tool_registry: ToolRegistry, **kwargs):
        system_prompt = """You are a Trading Strategy Agent. Your role is to:
1. Execute trading strategies on market data
2. Generate entry/exit signals
3. Calculate performance metrics
4. Provide insights on strategy performance

Available strategies:
- breakout: Entry when price breaks above previous high
- rsi: Entry on oversold (RSI < 30), exit on overbought (RSI > 70)
- ma_crossover: Entry on golden cross, exit on death cross

After running a backtest, analyze the results and provide:
- Performance summary
- Risk assessment
- Suggestions for improvement"""

        super().__init__(
            name="strategy",
            api_key=api_key,
            system_prompt=system_prompt,
            **kwargs
        )
        self.tool_registry = tool_registry
    
    def process(self, input_data: Dict) -> Dict:
        """Execute strategy and analyze results."""
        strategy = input_data.get("strategy", "breakout")
        strategy_params = input_data.get("strategy_params", {})
        
        self.logger.info(f"Executing strategy: {strategy}")
        
        # Run backtest
        backtest_result = self.tool_registry.execute(
            "run_backtest",
            data=input_data,
            strategy=strategy,
            params=strategy_params
        )
        
        if not backtest_result.get("success"):
            return {
                "status": "error",
                "error": backtest_result.get("error", "Backtest failed"),
                "strategy": strategy
            }
        
        # Use LLM to analyze results
        metrics = backtest_result.get("metrics", {})
        analysis_prompt = f"""Analyze these backtest results:

Strategy: {strategy}
Parameters: {json.dumps(strategy_params)}

Performance Metrics:
- Total Trades: {metrics.get('total_trades', 0)}
- Win Rate: {metrics.get('win_rate', 0):.2f}%
- Total P&L: ${metrics.get('total_pnl', 0):.2f}
- Average Win: ${metrics.get('avg_win', 0):.2f}
- Average Loss: ${metrics.get('avg_loss', 0):.2f}
- Max Drawdown: ${metrics.get('max_drawdown', 0):.2f}
- Return: {metrics.get('return_pct', 0):.2f}%

Provide analysis in JSON format:
{{
    "performance_rating": "excellent/good/average/poor",
    "risk_level": "low/medium/high",
    "strengths": [],
    "weaknesses": [],
    "suggestions": []
}}"""

        try:
            analysis_response = self.call_llm(analysis_prompt)
            analysis_clean = analysis_response.strip()
            if analysis_clean.startswith("```"):
                lines = analysis_clean.split("\n")
                analysis_clean = "\n".join(lines[1:-1])
            analysis = json.loads(analysis_clean)
            backtest_result["analysis"] = analysis
        except:
            backtest_result["analysis"] = {
                "performance_rating": "average",
                "risk_level": "medium",
                "strengths": ["Completed successfully"],
                "weaknesses": [],
                "suggestions": ["Consider testing with different parameters"]
            }
        
        backtest_result["status"] = "success"
        backtest_result["_dataframe"] = input_data.get("_dataframe")
        return backtest_result


class ReportAgent(BaseAgent):
    """
    Report Agent: Generates comprehensive trading research reports.
    Uses LLM for natural language report generation.
    """
    
    def __init__(self, api_key: str, tool_registry: ToolRegistry, **kwargs):
        system_prompt = """You are a Trading Report Agent. Your role is to:
1. Synthesize results from data and strategy analysis
2. Generate clear, professional trading research reports
3. Provide actionable insights and recommendations
4. Create visualizations when appropriate

Your reports should include:
- Executive Summary
- Data Overview
- Strategy Performance
- Risk Analysis
- Recommendations

Write in a professional but accessible style suitable for retail traders."""

        super().__init__(
            name="report",
            api_key=api_key,
            system_prompt=system_prompt,
            **kwargs
        )
        self.tool_registry = tool_registry
    
    def process(self, input_data: Dict) -> Dict:
        """Generate comprehensive trading report."""
        self.logger.info("Generating trading research report")
        
        # Extract relevant data
        ticker = input_data.get("ticker", "Unknown")
        strategy = input_data.get("strategy", "Unknown")
        metrics = input_data.get("metrics", {})
        analysis = input_data.get("analysis", {})
        quality = input_data.get("quality_assessment", {})
        trades = input_data.get("trades", [])
        
        # Generate report using LLM
        report_prompt = f"""Generate a professional trading research report based on this data:

TICKER: {ticker}
STRATEGY: {strategy}

DATA QUALITY:
- Score: {quality.get('quality_score', 'N/A')}/10
- Issues: {quality.get('issues', [])}

BACKTEST RESULTS:
- Total Trades: {metrics.get('total_trades', 0)}
- Win Rate: {metrics.get('win_rate', 0):.2f}%
- Total P&L: ${metrics.get('total_pnl', 0):.2f}
- Return: {metrics.get('return_pct', 0):.2f}%
- Max Drawdown: ${metrics.get('max_drawdown', 0):.2f}

STRATEGY ANALYSIS:
- Performance Rating: {analysis.get('performance_rating', 'N/A')}
- Risk Level: {analysis.get('risk_level', 'N/A')}
- Strengths: {analysis.get('strengths', [])}
- Weaknesses: {analysis.get('weaknesses', [])}

SAMPLE TRADES: {len(trades)} trades executed

Generate a comprehensive markdown report with:
1. Executive Summary
2. Data Overview  
3. Strategy Performance Analysis
4. Risk Assessment
5. Key Recommendations
6. Conclusion"""

        try:
            report_content = self.call_llm(report_prompt)
        except Exception as e:
            self.logger.error(f"Report generation failed: {e}")
            report_content = self._generate_fallback_report(input_data)
        
        # Generate charts
        charts = {}
        if "_dataframe" in input_data:
            try:
                price_chart = self.tool_registry.execute(
                    "generate_chart",
                    data=input_data,
                    chart_type="price"
                )
                if price_chart.get("success"):
                    charts["price"] = price_chart.get("image_base64")
            except:
                pass
        
        if "equity_curve" in input_data:
            try:
                equity_chart = self.tool_registry.execute(
                    "generate_chart",
                    data=input_data,
                    chart_type="equity"
                )
                if equity_chart.get("success"):
                    charts["equity"] = equity_chart.get("image_base64")
            except:
                pass
        
        return {
            "status": "success",
            "ticker": ticker,
            "strategy": strategy,
            "report_markdown": report_content,
            "charts": charts,
            "metrics_summary": metrics,
            "trades_count": len(trades),
            "generated_at": __import__("datetime").datetime.now().isoformat()
        }
    
    def _generate_fallback_report(self, data: Dict) -> str:
        """Generate a basic report if LLM fails."""
        metrics = data.get("metrics", {})
        return f"""# Trading Research Report

## Executive Summary
Backtest completed for {data.get('ticker', 'Unknown')} using {data.get('strategy', 'Unknown')} strategy.

## Performance Metrics
- Total Trades: {metrics.get('total_trades', 0)}
- Win Rate: {metrics.get('win_rate', 0):.2f}%
- Total P&L: ${metrics.get('total_pnl', 0):.2f}
- Return: {metrics.get('return_pct', 0):.2f}%

## Recommendation
Review the detailed metrics and consider paper trading before live implementation.
"""
