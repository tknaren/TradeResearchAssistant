"""
Multi-Agent Orchestrator for Trade Research Assistant.
Implements:
- Sequential agent execution
- Parallel agent execution
- Loop agents (iterative refinement)
- A2A Protocol messaging
"""
import json
import logging
import time
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

from src.agents.base import BaseAgent, AgentMessage, AgentMetrics
from src.agents.trading_agents import PlannerAgent, DataAgent, StrategyAgent, ReportAgent
from src.core.session_memory import InMemorySessionService, MemoryBank, ContextCompactor, Session
from src.core.tools import ToolRegistry, create_trading_tools

logger = logging.getLogger(__name__)


@dataclass
class ExecutionTrace:
    """Trace of agent execution for observability."""
    trace_id: str
    start_time: datetime
    end_time: Optional[datetime] = None
    agents_executed: List[str] = field(default_factory=list)
    messages: List[Dict] = field(default_factory=list)
    errors: List[Dict] = field(default_factory=list)
    metrics: Dict = field(default_factory=dict)
    
    def add_agent_execution(self, agent_name: str, duration_ms: float, success: bool):
        self.agents_executed.append(agent_name)
        self.metrics[agent_name] = {
            "duration_ms": duration_ms,
            "success": success,
            "timestamp": datetime.now().isoformat()
        }
    
    def add_message(self, message: AgentMessage):
        self.messages.append(message.to_dict())
    
    def add_error(self, agent_name: str, error: str):
        self.errors.append({
            "agent": agent_name,
            "error": error,
            "timestamp": datetime.now().isoformat()
        })
    
    def finalize(self):
        self.end_time = datetime.now()
    
    def to_dict(self) -> Dict:
        return {
            "trace_id": self.trace_id,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_ms": (self.end_time - self.start_time).total_seconds() * 1000 if self.end_time else None,
            "agents_executed": self.agents_executed,
            "messages_count": len(self.messages),
            "errors_count": len(self.errors),
            "metrics": self.metrics
        }


class AgentOrchestrator:
    """
    Orchestrates multiple agents with different execution patterns.
    Supports: sequential, parallel, loop, and A2A messaging.
    """
    
    def __init__(
        self,
        api_key: str,
        max_parallel_workers: int = 4,
        enable_memory: bool = True
    ):
        self.api_key = api_key
        self.max_workers = max_parallel_workers
        
        # Initialize tool registry
        self.tool_registry = create_trading_tools()
        
        # Initialize agents
        self.agents: Dict[str, BaseAgent] = {}
        self._initialize_agents()
        
        # Initialize session and memory
        self.session_service = InMemorySessionService() if enable_memory else None
        self.memory_bank = MemoryBank() if enable_memory else None
        self.context_compactor = ContextCompactor()
        
        # Execution tracking
        self.traces: List[ExecutionTrace] = []
        self._lock = threading.Lock()
        
        logger.info(f"Orchestrator initialized with {len(self.agents)} agents")
    
    def _initialize_agents(self):
        """Initialize all trading agents."""
        self.agents["planner"] = PlannerAgent(api_key=self.api_key)
        self.agents["data"] = DataAgent(api_key=self.api_key, tool_registry=self.tool_registry)
        self.agents["strategy"] = StrategyAgent(api_key=self.api_key, tool_registry=self.tool_registry)
        self.agents["report"] = ReportAgent(api_key=self.api_key, tool_registry=self.tool_registry)
        
        logger.info(f"Initialized agents: {list(self.agents.keys())}")
    
    def _create_trace(self) -> ExecutionTrace:
        """Create a new execution trace."""
        import uuid
        trace = ExecutionTrace(
            trace_id=str(uuid.uuid4())[:8],
            start_time=datetime.now()
        )
        self.traces.append(trace)
        return trace
    
    def _execute_agent(
        self,
        agent_name: str,
        input_data: Any,
        trace: ExecutionTrace
    ) -> Any:
        """Execute a single agent with tracing."""
        agent = self.agents.get(agent_name)
        if not agent:
            raise ValueError(f"Agent not found: {agent_name}")
        
        start_time = time.time()
        try:
            result = agent.run(input_data)
            duration_ms = (time.time() - start_time) * 1000
            trace.add_agent_execution(agent_name, duration_ms, True)
            logger.info(f"Agent '{agent_name}' completed in {duration_ms:.2f}ms")
            return result
        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            trace.add_agent_execution(agent_name, duration_ms, False)
            trace.add_error(agent_name, str(e))
            logger.error(f"Agent '{agent_name}' failed: {e}")
            raise
    
    def execute_sequential(
        self,
        agent_sequence: List[str],
        initial_input: Any,
        trace: Optional[ExecutionTrace] = None
    ) -> Any:
        """
        Execute agents in sequence, passing output to next agent.
        """
        trace = trace or self._create_trace()
        current_data = initial_input
        
        logger.info(f"Starting sequential execution: {agent_sequence}")
        
        for agent_name in agent_sequence:
            current_data = self._execute_agent(agent_name, current_data, trace)
            
            # Check for errors
            if isinstance(current_data, dict) and current_data.get("status") == "error":
                logger.warning(f"Agent '{agent_name}' returned error, stopping sequence")
                break
        
        trace.finalize()
        return current_data
    
    def execute_parallel(
        self,
        agent_tasks: Dict[str, Any],
        trace: Optional[ExecutionTrace] = None
    ) -> Dict[str, Any]:
        """
        Execute multiple agents in parallel.
        agent_tasks: {agent_name: input_data}
        """
        trace = trace or self._create_trace()
        results = {}
        
        logger.info(f"Starting parallel execution: {list(agent_tasks.keys())}")
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self._execute_agent, name, data, trace): name
                for name, data in agent_tasks.items()
            }
            
            for future in as_completed(futures):
                agent_name = futures[future]
                try:
                    results[agent_name] = future.result()
                except Exception as e:
                    results[agent_name] = {"status": "error", "error": str(e)}
        
        trace.finalize()
        return results
    
    def execute_loop(
        self,
        agent_name: str,
        initial_input: Any,
        condition_fn: Callable[[Any], bool],
        transform_fn: Callable[[Any], Any],
        max_iterations: int = 5,
        trace: Optional[ExecutionTrace] = None
    ) -> List[Any]:
        """
        Execute an agent in a loop until condition is met.
        
        Args:
            agent_name: Agent to execute repeatedly
            initial_input: Starting input
            condition_fn: Function that returns True to continue loop
            transform_fn: Function to transform output for next iteration
            max_iterations: Maximum loop iterations
        """
        trace = trace or self._create_trace()
        results = []
        current_input = initial_input
        
        logger.info(f"Starting loop execution for '{agent_name}' (max={max_iterations})")
        
        for i in range(max_iterations):
            result = self._execute_agent(agent_name, current_input, trace)
            results.append(result)
            
            # Check if we should continue
            if not condition_fn(result):
                logger.info(f"Loop condition met after {i + 1} iterations")
                break
            
            # Transform for next iteration
            current_input = transform_fn(result)
        
        trace.finalize()
        return results
    
    def send_a2a_message(
        self,
        from_agent: str,
        to_agent: str,
        content: Any,
        trace: Optional[ExecutionTrace] = None
    ) -> AgentMessage:
        """
        Send a message between agents using A2A protocol.
        """
        trace = trace or self._create_trace()
        
        sender = self.agents.get(from_agent)
        receiver = self.agents.get(to_agent)
        
        if not sender or not receiver:
            raise ValueError(f"Invalid agent: {from_agent} or {to_agent}")
        
        # Create and send message
        message = sender.send_message(to_agent, content)
        trace.add_message(message)
        
        # Receiver processes message
        response = receiver.receive_message(message)
        trace.add_message(response)
        
        return response
    
    def run_trading_research(
        self,
        query: str,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None
    ) -> Dict:
        """
        Main entry point: Run complete trading research pipeline.
        """
        trace = self._create_trace()
        logger.info(f"Starting trading research for query: {query[:50]}...")
        
        # Get or create session
        session = None
        if self.session_service and user_id:
            session = self.session_service.get_or_create_session(user_id, session_id)
            session.add_to_history("user", query)
        
        try:
            # Step 1: Planner creates execution plan
            plan = self._execute_agent("planner", {"query": query}, trace)
            
            if plan.get("status") == "error" or plan.get("clarification_needed"):
                return {
                    "status": "needs_clarification",
                    "message": plan.get("clarification_needed", plan.get("error")),
                    "trace": trace.to_dict()
                }
            
            # Step 2: Data Agent fetches and processes data
            data_input = {
                "ticker": plan.get("ticker", "AAPL"),
                "period": plan.get("period", "30d"),
                "interval": plan.get("interval", "1d"),
                "indicators": plan.get("indicators", ["SMA_20", "RSI"])
            }
            data_result = self._execute_agent("data", data_input, trace)
            
            if data_result.get("status") == "error":
                return {
                    "status": "error",
                    "stage": "data",
                    "error": data_result.get("error"),
                    "trace": trace.to_dict()
                }
            
            # Step 3: Strategy Agent runs backtest
            strategy_input = {
                **data_result,
                "strategy": plan.get("strategy", "breakout"),
                "strategy_params": plan.get("strategy_params", {})
            }
            strategy_result = self._execute_agent("strategy", strategy_input, trace)
            
            if strategy_result.get("status") == "error":
                return {
                    "status": "error", 
                    "stage": "strategy",
                    "error": strategy_result.get("error"),
                    "trace": trace.to_dict()
                }
            
            # Step 4: Report Agent generates report
            report_input = {
                **strategy_result,
                "ticker": plan.get("ticker"),
                "quality_assessment": data_result.get("quality_assessment", {})
            }
            report_result = self._execute_agent("report", report_input, trace)
            
            # Store in memory
            if self.memory_bank and user_id:
                self.memory_bank.store(
                    content={
                        "query": query,
                        "ticker": plan.get("ticker"),
                        "strategy": plan.get("strategy"),
                        "metrics": strategy_result.get("metrics", {})
                    },
                    memory_type="result",
                    user_id=user_id
                )
            
            # Update session
            if session:
                session.add_to_history("assistant", report_result.get("report_markdown", ""))
                session.set_state("last_ticker", plan.get("ticker"))
                session.set_state("last_strategy", plan.get("strategy"))
            
            trace.finalize()
            
            return {
                "status": "success",
                "plan": plan,
                "report": report_result,
                "trace": trace.to_dict(),
                "session_id": session.session_id if session else None
            }
            
        except Exception as e:
            logger.error(f"Trading research failed: {e}")
            trace.add_error("orchestrator", str(e))
            trace.finalize()
            return {
                "status": "error",
                "error": str(e),
                "trace": trace.to_dict()
            }
    
    def run_parallel_comparison(
        self,
        ticker: str,
        strategies: List[str],
        period: str = "30d"
    ) -> Dict:
        """
        Run multiple strategies in parallel for comparison.
        """
        trace = self._create_trace()
        logger.info(f"Running parallel comparison: {strategies} on {ticker}")
        
        # First fetch data once
        data = self.tool_registry.execute(
            "fetch_market_data",
            ticker=ticker,
            period=period
        )
        
        if not data.get("success"):
            return {"status": "error", "error": "Failed to fetch data"}
        
        # Run strategies in parallel
        strategy_tasks = {}
        for strategy in strategies:
            strategy_tasks[f"strategy_{strategy}"] = {
                **data,
                "strategy": strategy,
                "strategy_params": {}
            }
        
        # Execute parallel backtests
        with ThreadPoolExecutor(max_workers=min(len(strategies), self.max_workers)) as executor:
            futures = {}
            for strategy in strategies:
                future = executor.submit(
                    self.tool_registry.execute,
                    "run_backtest",
                    data=data,
                    strategy=strategy,
                    params={}
                )
                futures[future] = strategy
            
            results = {}
            for future in as_completed(futures):
                strategy = futures[future]
                try:
                    results[strategy] = future.result()
                except Exception as e:
                    results[strategy] = {"status": "error", "error": str(e)}
        
        # Compare results
        comparison = []
        for strategy, result in results.items():
            if result.get("success"):
                metrics = result.get("metrics", {})
                comparison.append({
                    "strategy": strategy,
                    "total_trades": metrics.get("total_trades", 0),
                    "win_rate": metrics.get("win_rate", 0),
                    "total_pnl": metrics.get("total_pnl", 0),
                    "return_pct": metrics.get("return_pct", 0)
                })
        
        # Sort by return
        comparison.sort(key=lambda x: x.get("return_pct", 0), reverse=True)
        
        trace.finalize()
        
        return {
            "status": "success",
            "ticker": ticker,
            "strategies_compared": strategies,
            "results": results,
            "comparison": comparison,
            "best_strategy": comparison[0]["strategy"] if comparison else None,
            "trace": trace.to_dict()
        }
    
    def run_iterative_optimization(
        self,
        ticker: str,
        strategy: str,
        param_name: str,
        param_values: List[Any],
        period: str = "30d"
    ) -> Dict:
        """
        Loop agent pattern: Iteratively test different parameter values.
        """
        trace = self._create_trace()
        logger.info(f"Running iterative optimization for {strategy} on {ticker}")
        
        # Fetch data once
        data = self.tool_registry.execute(
            "fetch_market_data",
            ticker=ticker,
            period=period
        )
        
        if not data.get("success"):
            return {"status": "error", "error": "Failed to fetch data"}
        
        # Loop through parameter values
        results = []
        best_result = None
        best_return = float('-inf')
        
        for value in param_values:
            params = {param_name: value}
            
            result = self.tool_registry.execute(
                "run_backtest",
                data=data,
                strategy=strategy,
                params=params
            )
            
            if result.get("success"):
                metrics = result.get("metrics", {})
                return_pct = metrics.get("return_pct", 0)
                
                results.append({
                    "param_value": value,
                    "return_pct": return_pct,
                    "win_rate": metrics.get("win_rate", 0),
                    "total_trades": metrics.get("total_trades", 0)
                })
                
                if return_pct > best_return:
                    best_return = return_pct
                    best_result = {
                        "param_value": value,
                        "metrics": metrics
                    }
        
        trace.finalize()
        
        return {
            "status": "success",
            "ticker": ticker,
            "strategy": strategy,
            "parameter": param_name,
            "iterations": len(param_values),
            "results": results,
            "best_result": best_result,
            "trace": trace.to_dict()
        }
    
    def get_metrics_summary(self) -> Dict:
        """Get aggregated metrics from all agents."""
        summary = {
            "agents": {},
            "tools": self.tool_registry.get_stats(),
            "traces": len(self.traces),
            "sessions": self.session_service.get_stats() if self.session_service else None,
            "memory": self.memory_bank.get_stats() if self.memory_bank else None
        }
        
        for name, agent in self.agents.items():
            summary["agents"][name] = agent.metrics.get_summary()
        
        return summary
    
    def get_recent_traces(self, n: int = 10) -> List[Dict]:
        """Get recent execution traces."""
        return [t.to_dict() for t in self.traces[-n:]]
