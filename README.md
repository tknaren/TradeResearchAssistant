# 📊 Trade Research Assistant (TRA)

An AI-powered multi-agent system for automated trading research, backtesting, and report generation.

## 🎯 Overview

Trade Research Assistant (TRA) is a sophisticated multi-agent pipeline that autonomously performs trading research. It enables natural language interaction for strategy requests, automatically fetches and cleans market data, runs trading strategies, and generates human-readable analysis reports.

## ✨ Features

### Multi-Agent Architecture
- **Planner Agent**: LLM-powered query interpretation and execution planning
- **Data Agent**: Market data fetching, validation, and indicator calculation
- **Strategy Agent**: Strategy execution, backtesting, and performance analysis
- **Report Agent**: Comprehensive report generation with visualizations

### Execution Patterns
- **Sequential Execution**: Agents execute in order, passing outputs downstream
- **Parallel Execution**: Run multiple strategies simultaneously for comparison
- **Loop Agents**: Iterative parameter optimization

### Tools Framework
- MCP-style tool definitions with schemas
- Built-in trading tools: data fetching, indicators, backtesting, charting
- Extensible tool registry

### Session & Memory
- **InMemorySessionService**: Session state management across interactions
- **MemoryBank**: Long-term storage for results, preferences, and context
- **ContextCompactor**: Intelligent context windowing for large datasets

### Observability
- Structured logging throughout
- Execution tracing with metrics
- Performance benchmarking

### Agent Evaluation
- Predefined test cases for each agent
- Custom validation functions
- Performance benchmarking

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    User Query                                │
│         "Backtest RSI strategy on AAPL for 3 months"        │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    ORCHESTRATOR                              │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐ │
│  │   Session   │  │   Memory    │  │   Execution Trace   │ │
│  │   Service   │  │    Bank     │  │                     │ │
│  └─────────────┘  └─────────────┘  └─────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌───────────────┐    ┌───────────────┐    ┌───────────────┐
│    PLANNER    │───▶│     DATA      │───▶│   STRATEGY    │
│    AGENT      │    │    AGENT      │    │    AGENT      │
│  (LLM-powered)│    │  (LLM-powered)│    │  (LLM-powered)│
└───────────────┘    └───────────────┘    └───────────────┘
        │                     │                     │
        │                     ▼                     │
        │            ┌───────────────┐              │
        │            │  TOOL REGISTRY│              │
        │            │ • fetch_data  │              │
        │            │ • indicators  │              │
        │            │ • backtest    │              │
        │            │ • charts      │              │
        │            └───────────────┘              │
        │                                           │
        └───────────────────┬───────────────────────┘
                            ▼
                   ┌───────────────┐
                   │    REPORT     │
                   │    AGENT      │
                   │  (LLM-powered)│
                   └───────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    Research Report                           │
│  • Executive Summary    • Strategy Performance              │
│  • Data Overview        • Risk Analysis                     │
│  • Charts               • Recommendations                   │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/tknaren/TradeResearchAssistant.git
cd TradeResearchAssistant

# Install dependencies
pip install -r requirements.txt

# Set your API key
export GOOGLE_API_KEY="your-gemini-api-key"
```

### Usage

#### Command Line Interface

```bash
# Interactive mode
python main.py

# Single query
python main.py -q "Backtest breakout strategy on AAPL for 30 days"

# Specific ticker and strategy
python main.py -t AAPL -s rsi -p 3mo

# Compare all strategies
python main.py -t MSFT --compare

# Run evaluation
python main.py --evaluate

# Show metrics
python main.py --metrics
```

#### Python API

```python
from main import create_app

# Initialize
app = create_app(api_key="your-api-key")

# Run trading research
result = app.run_trading_research(
    query="Backtest RSI strategy on GOOGL for 3 months",
    user_id="user123"
)

print(result["report"]["report_markdown"])

# Compare strategies in parallel
comparison = app.run_parallel_comparison(
    ticker="AAPL",
    strategies=["breakout", "rsi", "ma_crossover"]
)
print(f"Best strategy: {comparison['best_strategy']}")

# Iterative optimization
optimization = app.run_iterative_optimization(
    ticker="AAPL",
    strategy="rsi",
    param_name="oversold",
    param_values=[20, 25, 30, 35]
)
```

## 📁 Project Structure

```
TradeResearchAssistant/
├── main.py                 # Main application entry point
├── requirements.txt        # Dependencies
├── Dockerfile              # Container deployment
│
├── src/
│   ├── agents/             # LLM-powered agents
│   │   ├── base.py         # BaseAgent with LLM, tools, metrics
│   │   └── trading_agents.py  # Planner, Data, Strategy, Report agents
│   │
│   ├── core/               # Core infrastructure
│   │   ├── tools.py        # Tool framework with MCP-style schemas
│   │   ├── session_memory.py  # Session service & MemoryBank
│   │   ├── orchestrator.py # Multi-agent orchestration
│   │   └── evaluation.py   # Agent evaluation framework
│   │
│   ├── components/         # Legacy components (preserved)
│   └── config/             # Configuration files
│
├── tests/                  # Test suite
│   └── test_enhanced_system.py
│
└── web/                    # Web interface (ADK)
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `GOOGLE_API_KEY` | Google Gemini API key | Yes |
| `GEMINI_API_KEY` | Alternative API key name | Yes (if GOOGLE_API_KEY not set) |

### Supported Strategies

| Strategy | Description | Parameters |
|----------|-------------|------------|
| `breakout` | Entry on price breakout above prior high | `lookback`: Window size (default: 20) |
| `rsi` | Entry on oversold, exit on overbought | `oversold`: RSI threshold (default: 30), `overbought`: (default: 70) |
| `ma_crossover` | Entry on golden cross, exit on death cross | `fast_period`: (default: 10), `slow_period`: (default: 30) |

### Supported Indicators

- `SMA_20`, `SMA_50`: Simple Moving Averages
- `RSI`: Relative Strength Index
- `MACD`: Moving Average Convergence Divergence
- `BOLLINGER`: Bollinger Bands
- `ATR`: Average True Range

## 📊 Requirements Compliance

| Requirement | Status | Implementation |
|-------------|--------|----------------|
| **Multi-Agent System** | | |
| Agent powered by LLM | ✅ | All 4 agents use Gemini for reasoning |
| Parallel agents | ✅ | `execute_parallel()`, `run_parallel_comparison()` |
| Sequential agents | ✅ | `execute_sequential()`, main pipeline |
| Loop agents | ✅ | `execute_loop()`, `run_iterative_optimization()` |
| **Tools** | | |
| MCP-style tools | ✅ | `Tool` class with schemas |
| Custom tools | ✅ | 5 built-in trading tools |
| Built-in tools | ✅ | Data fetch, indicators, backtest, charts |
| Long-running operations | ⚠️ | Basic support via orchestrator |
| **Sessions & Memory** | | |
| Session management | ✅ | `InMemorySessionService` |
| Long-term memory | ✅ | `MemoryBank` with type/user indexes |
| **Context Engineering** | | |
| Context compaction | ✅ | `ContextCompactor` with windowing |
| **Observability** | | |
| Logging | ✅ | Structured logging throughout |
| Tracing | ✅ | `ExecutionTrace` with metrics |
| Metrics | ✅ | `AgentMetrics`, tool stats |
| **Agent Evaluation** | ✅ | `AgentEvaluator` with test cases |
| **A2A Protocol** | ✅ | `AgentMessage`, `send_a2a_message()` |
| **Agent Deployment** | ✅ | Dockerfile, CLI, Python API |

**Score: 14/18 requirements fully met**

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test class
pytest tests/test_enhanced_system.py::TestMemoryBank -v
```

## 🐳 Docker Deployment

```bash
# Build image
docker build -t trade-research-assistant .

# Run container
docker run -e GOOGLE_API_KEY="your-key" -p 8080:8080 trade-research-assistant
```

## 📝 License

MIT License - see LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests
5. Submit a pull request

## 📧 Contact

For questions and support, please open an issue on GitHub.
