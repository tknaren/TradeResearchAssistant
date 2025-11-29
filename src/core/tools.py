"""
Tools Framework for Trade Research Assistant.
Implements MCP-style tool definitions with proper schemas.
"""
import json
import pandas as pd
import numpy as np
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


@dataclass 
class ToolSchema:
    """Schema definition for a tool parameter."""
    name: str
    type: str  # string, number, integer, boolean, array, object
    description: str
    required: bool = True
    default: Any = None
    enum: Optional[List[Any]] = None


class Tool:
    """
    Base Tool class with MCP-style interface.
    Provides schema validation, execution, and error handling.
    """
    
    def __init__(
        self,
        name: str,
        description: str,
        parameters: List[ToolSchema],
        handler: Callable
    ):
        self.name = name
        self.description = description
        self.parameters = {p.name: p for p in parameters}
        self.handler = handler
        self.call_count = 0
        self.error_count = 0
        logger.info(f"Tool '{name}' initialized with {len(parameters)} parameters")
    
    def get_schema(self) -> Dict:
        """Get tool schema in MCP/OpenAPI format."""
        properties = {}
        required = []
        
        for param in self.parameters.values():
            prop = {
                "type": param.type,
                "description": param.description
            }
            if param.enum:
                prop["enum"] = param.enum
            if param.default is not None:
                prop["default"] = param.default
            
            properties[param.name] = prop
            if param.required:
                required.append(param.name)
        
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required
            }
        }
    
    def validate_params(self, params: Dict) -> Dict:
        """Validate and normalize parameters."""
        validated = {}
        
        for name, schema in self.parameters.items():
            if name in params:
                validated[name] = params[name]
            elif schema.required:
                raise ValueError(f"Missing required parameter: {name}")
            elif schema.default is not None:
                validated[name] = schema.default
        
        return validated
    
    def execute(self, **kwargs) -> Any:
        """Execute the tool with validation."""
        self.call_count += 1
        logger.info(f"Executing tool '{self.name}' (call #{self.call_count})")
        
        try:
            validated_params = self.validate_params(kwargs)
            result = self.handler(**validated_params)
            logger.debug(f"Tool '{self.name}' completed successfully")
            return result
        except Exception as e:
            self.error_count += 1
            logger.error(f"Tool '{self.name}' failed: {e}")
            raise
    
    def __call__(self, **kwargs) -> Any:
        return self.execute(**kwargs)


class ToolRegistry:
    """
    Registry for managing tools with MCP-style interface.
    """
    
    def __init__(self):
        self._tools: Dict[str, Tool] = {}
        logger.info("ToolRegistry initialized")
    
    def register(self, tool: Tool):
        """Register a tool."""
        self._tools[tool.name] = tool
        logger.info(f"Registered tool: {tool.name}")
    
    def get(self, name: str) -> Optional[Tool]:
        """Get a tool by name."""
        return self._tools.get(name)
    
    def list_tools(self) -> List[str]:
        """List all registered tool names."""
        return list(self._tools.keys())
    
    def get_all_schemas(self) -> List[Dict]:
        """Get schemas for all tools (for LLM function calling)."""
        return [tool.get_schema() for tool in self._tools.values()]
    
    def execute(self, name: str, **kwargs) -> Any:
        """Execute a tool by name."""
        tool = self._tools.get(name)
        if not tool:
            raise ValueError(f"Tool not found: {name}")
        return tool.execute(**kwargs)
    
    def get_stats(self) -> Dict:
        """Get usage statistics for all tools."""
        return {
            name: {"calls": tool.call_count, "errors": tool.error_count}
            for name, tool in self._tools.items()
        }


# ============================================================================
# Built-in Trading Tools
# ============================================================================

def fetch_market_data(
    ticker: str,
    period: str = "30d",
    interval: str = "1d"
) -> Dict:
    """Fetch market data using yfinance."""
    import yfinance as yf
    
    logger.info(f"Fetching data for {ticker} (period={period}, interval={interval})")
    
    try:
        df = yf.download(tickers=ticker, period=period, interval=interval, progress=False)
        if df.empty:
            return {"error": f"No data found for {ticker}", "success": False}
        
        df = df.dropna()
        
        # Convert to serializable format
        data = {
            "ticker": ticker,
            "period": period,
            "interval": interval,
            "start_date": str(df.index[0]),
            "end_date": str(df.index[-1]),
            "rows": len(df),
            "columns": list(df.columns),
            "latest_close": float(df['Close'].iloc[-1]) if 'Close' in df.columns else None,
            "data_preview": df.tail(5).to_dict(),
            "success": True
        }
        
        # Store full dataframe in metadata for downstream use
        data["_dataframe"] = df
        
        return data
    except Exception as e:
        logger.error(f"Failed to fetch data for {ticker}: {e}")
        return {"error": str(e), "success": False}


def calculate_indicators(
    data: Dict,
    indicators: List[str]
) -> Dict:
    """Calculate technical indicators on market data."""
    logger.info(f"Calculating indicators: {indicators}")
    
    df = data.get("_dataframe")
    if df is None:
        return {"error": "No dataframe in data", "success": False}
    
    df = df.copy()
    results = {"indicators": {}, "success": True}
    
    for indicator in indicators:
        try:
            if indicator.upper() == "SMA_20":
                df['SMA_20'] = df['Close'].rolling(window=20).mean()
                results["indicators"]["SMA_20"] = float(df['SMA_20'].iloc[-1])
            
            elif indicator.upper() == "SMA_50":
                df['SMA_50'] = df['Close'].rolling(window=50).mean()
                results["indicators"]["SMA_50"] = float(df['SMA_50'].iloc[-1])
            
            elif indicator.upper() == "RSI":
                delta = df['Close'].diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
                rs = gain / loss
                df['RSI'] = 100 - (100 / (1 + rs))
                results["indicators"]["RSI"] = float(df['RSI'].iloc[-1])
            
            elif indicator.upper() == "MACD":
                exp1 = df['Close'].ewm(span=12, adjust=False).mean()
                exp2 = df['Close'].ewm(span=26, adjust=False).mean()
                df['MACD'] = exp1 - exp2
                df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
                results["indicators"]["MACD"] = float(df['MACD'].iloc[-1])
                results["indicators"]["MACD_Signal"] = float(df['MACD_Signal'].iloc[-1])
            
            elif indicator.upper() == "BOLLINGER":
                df['BB_Middle'] = df['Close'].rolling(window=20).mean()
                df['BB_Std'] = df['Close'].rolling(window=20).std()
                df['BB_Upper'] = df['BB_Middle'] + (df['BB_Std'] * 2)
                df['BB_Lower'] = df['BB_Middle'] - (df['BB_Std'] * 2)
                results["indicators"]["BB_Upper"] = float(df['BB_Upper'].iloc[-1])
                results["indicators"]["BB_Middle"] = float(df['BB_Middle'].iloc[-1])
                results["indicators"]["BB_Lower"] = float(df['BB_Lower'].iloc[-1])
            
            elif indicator.upper() == "ATR":
                high_low = df['High'] - df['Low']
                high_close = np.abs(df['High'] - df['Close'].shift())
                low_close = np.abs(df['Low'] - df['Close'].shift())
                tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
                df['ATR'] = tr.rolling(window=14).mean()
                results["indicators"]["ATR"] = float(df['ATR'].iloc[-1])
                
        except Exception as e:
            logger.warning(f"Failed to calculate {indicator}: {e}")
            results["indicators"][indicator] = f"Error: {str(e)}"
    
    results["_dataframe"] = df
    return results


def run_backtest(
    data: Dict,
    strategy: str,
    params: Optional[Dict] = None
) -> Dict:
    """Run a backtest with specified strategy."""
    logger.info(f"Running backtest with strategy: {strategy}")
    
    df = data.get("_dataframe")
    if df is None:
        return {"error": "No dataframe in data", "success": False}
    
    df = df.copy()
    params = params or {}
    trades = []
    capital = params.get("initial_capital", 10000.0)
    equity = [capital]
    position = None
    
    try:
        if strategy.lower() == "breakout":
            lookback = params.get("lookback", 20)
            df['prev_high'] = df['High'].rolling(window=lookback).max().shift(1)
            df['prev_low'] = df['Low'].rolling(window=lookback).min().shift(1)
            
            for i in range(lookback + 1, len(df) - 1):
                row = df.iloc[i]
                
                if position is None and row['Close'] > row['prev_high']:
                    # Enter long
                    position = {
                        'entry_time': str(row.name),
                        'entry_price': float(row['Close']),
                        'type': 'long'
                    }
                
                elif position is not None:
                    # Exit on next candle
                    exit_price = float(df['Close'].iloc[i + 1])
                    pnl = exit_price - position['entry_price']
                    trades.append({
                        **position,
                        'exit_time': str(df.index[i + 1]),
                        'exit_price': exit_price,
                        'pnl': pnl
                    })
                    capital += pnl
                    position = None
                
                equity.append(capital)
        
        elif strategy.lower() == "rsi":
            # Calculate RSI
            delta = df['Close'].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            df['RSI'] = 100 - (100 / (1 + rs))
            
            oversold = params.get("oversold", 30)
            overbought = params.get("overbought", 70)
            
            for i in range(15, len(df) - 1):
                row = df.iloc[i]
                
                if position is None and row['RSI'] < oversold:
                    position = {
                        'entry_time': str(row.name),
                        'entry_price': float(row['Close']),
                        'type': 'long',
                        'entry_rsi': float(row['RSI'])
                    }
                
                elif position is not None and row['RSI'] > overbought:
                    exit_price = float(row['Close'])
                    pnl = exit_price - position['entry_price']
                    trades.append({
                        **position,
                        'exit_time': str(row.name),
                        'exit_price': exit_price,
                        'pnl': pnl,
                        'exit_rsi': float(row['RSI'])
                    })
                    capital += pnl
                    position = None
                
                equity.append(capital)
        
        elif strategy.lower() == "ma_crossover":
            fast_period = params.get("fast_period", 10)
            slow_period = params.get("slow_period", 30)
            
            df['fast_ma'] = df['Close'].rolling(window=fast_period).mean()
            df['slow_ma'] = df['Close'].rolling(window=slow_period).mean()
            
            for i in range(slow_period + 1, len(df) - 1):
                row = df.iloc[i]
                prev_row = df.iloc[i - 1]
                
                # Golden cross (fast crosses above slow)
                if (position is None and 
                    prev_row['fast_ma'] <= prev_row['slow_ma'] and 
                    row['fast_ma'] > row['slow_ma']):
                    position = {
                        'entry_time': str(row.name),
                        'entry_price': float(row['Close']),
                        'type': 'long',
                        'signal': 'golden_cross'
                    }
                
                # Death cross (fast crosses below slow)
                elif (position is not None and 
                      prev_row['fast_ma'] >= prev_row['slow_ma'] and 
                      row['fast_ma'] < row['slow_ma']):
                    exit_price = float(row['Close'])
                    pnl = exit_price - position['entry_price']
                    trades.append({
                        **position,
                        'exit_time': str(row.name),
                        'exit_price': exit_price,
                        'pnl': pnl,
                        'signal': 'death_cross'
                    })
                    capital += pnl
                    position = None
                
                equity.append(capital)
        
        # Calculate metrics
        if trades:
            wins = [t for t in trades if t['pnl'] > 0]
            losses = [t for t in trades if t['pnl'] <= 0]
            
            metrics = {
                "total_trades": len(trades),
                "winning_trades": len(wins),
                "losing_trades": len(losses),
                "win_rate": len(wins) / len(trades) * 100,
                "total_pnl": sum(t['pnl'] for t in trades),
                "avg_win": np.mean([t['pnl'] for t in wins]) if wins else 0,
                "avg_loss": np.mean([t['pnl'] for t in losses]) if losses else 0,
                "max_drawdown": min(equity) - max(equity[:equity.index(min(equity))+1]) if equity else 0,
                "final_capital": capital,
                "return_pct": (capital - 10000) / 10000 * 100
            }
        else:
            metrics = {
                "total_trades": 0,
                "message": "No trades generated"
            }
        
        return {
            "strategy": strategy,
            "params": params,
            "trades": trades,
            "metrics": metrics,
            "equity_curve": equity,
            "success": True
        }
        
    except Exception as e:
        logger.error(f"Backtest failed: {e}")
        return {"error": str(e), "success": False}


def generate_chart(
    data: Dict,
    chart_type: str = "price",
    include_signals: bool = False
) -> Dict:
    """Generate chart data for visualization."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import io
    import base64
    
    logger.info(f"Generating {chart_type} chart")
    
    df = data.get("_dataframe")
    if df is None:
        return {"error": "No dataframe in data", "success": False}
    
    try:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        if chart_type == "price":
            ax.plot(df.index, df['Close'], label='Close Price', linewidth=1)
            if 'SMA_20' in df.columns:
                ax.plot(df.index, df['SMA_20'], label='SMA 20', linewidth=0.8)
            if 'SMA_50' in df.columns:
                ax.plot(df.index, df['SMA_50'], label='SMA 50', linewidth=0.8)
            ax.set_title(f"Price Chart")
            ax.legend()
        
        elif chart_type == "equity":
            equity = data.get("equity_curve", [])
            if equity:
                ax.plot(equity, label='Equity', linewidth=1)
                ax.set_title("Equity Curve")
                ax.axhline(y=10000, color='gray', linestyle='--', label='Starting Capital')
                ax.legend()
        
        elif chart_type == "rsi":
            if 'RSI' in df.columns:
                ax.plot(df.index, df['RSI'], label='RSI', linewidth=1)
                ax.axhline(y=70, color='red', linestyle='--', label='Overbought')
                ax.axhline(y=30, color='green', linestyle='--', label='Oversold')
                ax.set_title("RSI Indicator")
                ax.legend()
        
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Convert to base64
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=100)
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.getvalue()).decode()
        plt.close()
        
        return {
            "chart_type": chart_type,
            "image_base64": image_base64,
            "success": True
        }
        
    except Exception as e:
        logger.error(f"Chart generation failed: {e}")
        return {"error": str(e), "success": False}


def search_ticker_info(ticker: str) -> Dict:
    """Search for ticker information."""
    import yfinance as yf
    
    logger.info(f"Searching info for {ticker}")
    
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        
        return {
            "ticker": ticker,
            "name": info.get("longName", "N/A"),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "market_cap": info.get("marketCap", "N/A"),
            "pe_ratio": info.get("trailingPE", "N/A"),
            "dividend_yield": info.get("dividendYield", "N/A"),
            "52_week_high": info.get("fiftyTwoWeekHigh", "N/A"),
            "52_week_low": info.get("fiftyTwoWeekLow", "N/A"),
            "avg_volume": info.get("averageVolume", "N/A"),
            "success": True
        }
    except Exception as e:
        logger.error(f"Failed to get info for {ticker}: {e}")
        return {"error": str(e), "success": False}


# ============================================================================
# Tool Factory - Creates pre-configured tools
# ============================================================================

def create_trading_tools() -> ToolRegistry:
    """Create and register all trading tools."""
    registry = ToolRegistry()
    
    # Fetch Market Data Tool
    registry.register(Tool(
        name="fetch_market_data",
        description="Fetch historical market data for a stock ticker using yfinance. Returns OHLCV data.",
        parameters=[
            ToolSchema("ticker", "string", "Stock ticker symbol (e.g., AAPL, GOOGL)", required=True),
            ToolSchema("period", "string", "Data period (e.g., 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max)", required=False, default="30d"),
            ToolSchema("interval", "string", "Data interval (e.g., 1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo)", required=False, default="1d")
        ],
        handler=fetch_market_data
    ))
    
    # Calculate Indicators Tool
    registry.register(Tool(
        name="calculate_indicators",
        description="Calculate technical indicators on market data. Supports SMA_20, SMA_50, RSI, MACD, BOLLINGER, ATR.",
        parameters=[
            ToolSchema("data", "object", "Market data object from fetch_market_data", required=True),
            ToolSchema("indicators", "array", "List of indicators to calculate", required=True)
        ],
        handler=calculate_indicators
    ))
    
    # Run Backtest Tool
    registry.register(Tool(
        name="run_backtest",
        description="Run a trading strategy backtest. Supports strategies: breakout, rsi, ma_crossover.",
        parameters=[
            ToolSchema("data", "object", "Market data object from fetch_market_data", required=True),
            ToolSchema("strategy", "string", "Strategy name: breakout, rsi, or ma_crossover", required=True, enum=["breakout", "rsi", "ma_crossover"]),
            ToolSchema("params", "object", "Strategy-specific parameters", required=False, default={})
        ],
        handler=run_backtest
    ))
    
    # Generate Chart Tool
    registry.register(Tool(
        name="generate_chart",
        description="Generate a chart visualization. Types: price, equity, rsi.",
        parameters=[
            ToolSchema("data", "object", "Data object containing _dataframe or equity_curve", required=True),
            ToolSchema("chart_type", "string", "Chart type: price, equity, or rsi", required=False, default="price", enum=["price", "equity", "rsi"]),
            ToolSchema("include_signals", "boolean", "Whether to include trading signals on chart", required=False, default=False)
        ],
        handler=generate_chart
    ))
    
    # Search Ticker Info Tool
    registry.register(Tool(
        name="search_ticker_info",
        description="Get fundamental information about a stock ticker.",
        parameters=[
            ToolSchema("ticker", "string", "Stock ticker symbol", required=True)
        ],
        handler=search_ticker_info
    ))
    
    logger.info(f"Created trading tools registry with {len(registry.list_tools())} tools")
    return registry
