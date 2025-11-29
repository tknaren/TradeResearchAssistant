"""
Agent Evaluation Framework for Trade Research Assistant.
Implements evaluation metrics, test cases, and benchmarking.
"""
import json
import logging
import time
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class EvaluationCase:
    """A single evaluation test case."""
    case_id: str
    name: str
    description: str
    input_data: Any
    expected_output: Optional[Dict] = None
    validation_fn: Optional[Callable[[Any], bool]] = None
    tags: List[str] = field(default_factory=list)
    
    def validate(self, actual_output: Any) -> bool:
        """Validate output against expected or using custom function."""
        if self.validation_fn:
            return self.validation_fn(actual_output)
        
        if self.expected_output is None:
            return True
        
        # Compare key fields if expected_output is a dict
        if isinstance(self.expected_output, dict) and isinstance(actual_output, dict):
            for key, expected_value in self.expected_output.items():
                if key not in actual_output:
                    return False
                if expected_value is not None and actual_output[key] != expected_value:
                    return False
            return True
        
        return self.expected_output == actual_output


@dataclass
class EvaluationResult:
    """Result of a single evaluation."""
    case_id: str
    passed: bool
    duration_ms: float
    actual_output: Any
    error: Optional[str] = None
    metrics: Dict = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class EvaluationReport:
    """Complete evaluation report."""
    report_id: str
    started_at: datetime
    completed_at: Optional[datetime] = None
    results: List[EvaluationResult] = field(default_factory=list)
    summary: Dict = field(default_factory=dict)
    
    def add_result(self, result: EvaluationResult):
        self.results.append(result)
    
    def finalize(self):
        self.completed_at = datetime.now()
        
        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed)
        failed = total - passed
        
        durations = [r.duration_ms for r in self.results]
        
        self.summary = {
            "total_cases": total,
            "passed": passed,
            "failed": failed,
            "pass_rate": passed / total * 100 if total > 0 else 0,
            "avg_duration_ms": sum(durations) / len(durations) if durations else 0,
            "min_duration_ms": min(durations) if durations else 0,
            "max_duration_ms": max(durations) if durations else 0,
            "total_duration_ms": (self.completed_at - self.started_at).total_seconds() * 1000
        }
    
    def to_dict(self) -> Dict:
        return {
            "report_id": self.report_id,
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "summary": self.summary,
            "results": [
                {
                    "case_id": r.case_id,
                    "passed": r.passed,
                    "duration_ms": r.duration_ms,
                    "error": r.error
                }
                for r in self.results
            ]
        }


class AgentEvaluator:
    """
    Evaluates agent performance using predefined test cases.
    """
    
    def __init__(self):
        self.test_cases: Dict[str, List[EvaluationCase]] = {}
        self.reports: List[EvaluationReport] = []
        self._initialize_default_cases()
        logger.info("AgentEvaluator initialized")
    
    def _initialize_default_cases(self):
        """Initialize default evaluation test cases."""
        
        # Planner Agent test cases
        self.test_cases["planner"] = [
            EvaluationCase(
                case_id="planner_001",
                name="Basic ticker extraction",
                description="Extract ticker from simple request",
                input_data={"query": "Backtest breakout strategy on AAPL for last 30 days"},
                expected_output={"ticker": "AAPL", "strategy": "breakout"},
                tags=["basic", "extraction"]
            ),
            EvaluationCase(
                case_id="planner_002",
                name="Multiple parameters extraction",
                description="Extract ticker, strategy, and timeframe",
                input_data={"query": "Run RSI strategy on GOOGL with 1 hour candles for 3 months"},
                validation_fn=lambda x: (
                    x.get("ticker") == "GOOGL" and 
                    x.get("strategy") == "rsi" and
                    "1h" in str(x.get("interval", "")).lower()
                ),
                tags=["complex", "extraction"]
            ),
            EvaluationCase(
                case_id="planner_003",
                name="Ambiguous request handling",
                description="Handle request without clear ticker",
                input_data={"query": "Show me some trading analysis"},
                validation_fn=lambda x: "clarification" in str(x).lower() or x.get("status") == "partial",
                tags=["edge_case", "error_handling"]
            ),
        ]
        
        # Data Agent test cases
        self.test_cases["data"] = [
            EvaluationCase(
                case_id="data_001",
                name="Valid ticker data fetch",
                description="Fetch data for valid ticker",
                input_data={"ticker": "AAPL", "period": "5d", "interval": "1d", "indicators": []},
                validation_fn=lambda x: x.get("success") == True and x.get("rows", 0) > 0,
                tags=["basic", "fetch"]
            ),
            EvaluationCase(
                case_id="data_002",
                name="Indicator calculation",
                description="Calculate RSI indicator",
                input_data={"ticker": "AAPL", "period": "30d", "interval": "1d", "indicators": ["RSI"]},
                validation_fn=lambda x: (
                    x.get("success") == True and 
                    "RSI" in x.get("indicators", {})
                ),
                tags=["indicators", "calculation"]
            ),
            EvaluationCase(
                case_id="data_003",
                name="Invalid ticker handling",
                description="Handle invalid ticker gracefully",
                input_data={"ticker": "INVALIDTICKER123", "period": "5d", "interval": "1d", "indicators": []},
                validation_fn=lambda x: x.get("success") == False or x.get("rows", 0) == 0,
                tags=["error_handling", "edge_case"]
            ),
        ]
        
        # Strategy Agent test cases  
        self.test_cases["strategy"] = [
            EvaluationCase(
                case_id="strategy_001",
                name="Breakout strategy execution",
                description="Run breakout strategy successfully",
                input_data={
                    "strategy": "breakout",
                    "strategy_params": {"lookback": 20}
                },
                validation_fn=lambda x: (
                    x.get("success") == True and 
                    "metrics" in x and
                    isinstance(x.get("trades"), list)
                ),
                tags=["basic", "breakout"]
            ),
            EvaluationCase(
                case_id="strategy_002",
                name="RSI strategy execution",
                description="Run RSI strategy successfully",
                input_data={
                    "strategy": "rsi",
                    "strategy_params": {"oversold": 30, "overbought": 70}
                },
                validation_fn=lambda x: x.get("success") == True and "metrics" in x,
                tags=["basic", "rsi"]
            ),
            EvaluationCase(
                case_id="strategy_003",
                name="MA crossover strategy",
                description="Run MA crossover strategy",
                input_data={
                    "strategy": "ma_crossover",
                    "strategy_params": {"fast_period": 10, "slow_period": 30}
                },
                validation_fn=lambda x: x.get("success") == True,
                tags=["basic", "ma_crossover"]
            ),
        ]
        
        # Report Agent test cases
        self.test_cases["report"] = [
            EvaluationCase(
                case_id="report_001",
                name="Report generation",
                description="Generate markdown report",
                input_data={
                    "ticker": "AAPL",
                    "strategy": "breakout",
                    "metrics": {"total_trades": 10, "win_rate": 60, "total_pnl": 500},
                    "analysis": {"performance_rating": "good"},
                    "trades": []
                },
                validation_fn=lambda x: (
                    x.get("status") == "success" and
                    len(x.get("report_markdown", "")) > 100
                ),
                tags=["basic", "generation"]
            ),
        ]
        
        # Integration test cases
        self.test_cases["integration"] = [
            EvaluationCase(
                case_id="integration_001",
                name="Full pipeline execution",
                description="Run complete trading research pipeline",
                input_data="Backtest breakout strategy on MSFT for last 30 days",
                validation_fn=lambda x: (
                    x.get("status") == "success" and
                    "report" in x and
                    "trace" in x
                ),
                tags=["integration", "e2e"]
            ),
            EvaluationCase(
                case_id="integration_002",
                name="Parallel comparison",
                description="Compare multiple strategies in parallel",
                input_data={
                    "ticker": "AAPL",
                    "strategies": ["breakout", "rsi"],
                    "period": "30d"
                },
                validation_fn=lambda x: (
                    x.get("status") == "success" and
                    "comparison" in x and
                    len(x.get("results", {})) == 2
                ),
                tags=["integration", "parallel"]
            ),
        ]
        
        logger.info(f"Initialized {sum(len(cases) for cases in self.test_cases.values())} test cases")
    
    def add_test_case(self, agent_name: str, case: EvaluationCase):
        """Add a custom test case."""
        if agent_name not in self.test_cases:
            self.test_cases[agent_name] = []
        self.test_cases[agent_name].append(case)
    
    def evaluate_agent(
        self,
        agent_name: str,
        agent_fn: Callable[[Any], Any],
        tags: Optional[List[str]] = None
    ) -> EvaluationReport:
        """
        Evaluate an agent using its test cases.
        
        Args:
            agent_name: Name of agent to evaluate
            agent_fn: Function to call for each test case
            tags: Filter test cases by tags
        """
        import uuid
        
        report = EvaluationReport(
            report_id=f"{agent_name}_{str(uuid.uuid4())[:8]}",
            started_at=datetime.now()
        )
        
        cases = self.test_cases.get(agent_name, [])
        
        # Filter by tags if specified
        if tags:
            cases = [c for c in cases if any(t in c.tags for t in tags)]
        
        logger.info(f"Evaluating agent '{agent_name}' with {len(cases)} test cases")
        
        for case in cases:
            start_time = time.time()
            error = None
            actual_output = None
            passed = False
            
            try:
                actual_output = agent_fn(case.input_data)
                passed = case.validate(actual_output)
            except Exception as e:
                error = str(e)
                passed = False
            
            duration_ms = (time.time() - start_time) * 1000
            
            result = EvaluationResult(
                case_id=case.case_id,
                passed=passed,
                duration_ms=duration_ms,
                actual_output=actual_output,
                error=error
            )
            
            report.add_result(result)
            
            status = "✓" if passed else "✗"
            logger.info(f"  {status} {case.case_id}: {case.name} ({duration_ms:.2f}ms)")
        
        report.finalize()
        self.reports.append(report)
        
        logger.info(f"Evaluation complete: {report.summary['passed']}/{report.summary['total_cases']} passed")
        
        return report
    
    def evaluate_all(
        self,
        orchestrator,
        tags: Optional[List[str]] = None
    ) -> Dict[str, EvaluationReport]:
        """
        Evaluate all agents in the orchestrator.
        """
        reports = {}
        
        # Evaluate individual agents
        for agent_name in ["planner", "data", "strategy", "report"]:
            if agent_name in orchestrator.agents:
                agent = orchestrator.agents[agent_name]
                
                # For data and strategy agents, we need to provide data context
                if agent_name == "data":
                    reports[agent_name] = self.evaluate_agent(
                        agent_name,
                        lambda x: agent.run(x),
                        tags
                    )
                elif agent_name in ["strategy", "report"]:
                    # These need data context - skip individual eval or provide mock data
                    logger.info(f"Skipping individual eval for {agent_name} (requires data context)")
                else:
                    reports[agent_name] = self.evaluate_agent(
                        agent_name,
                        lambda x: agent.run(x),
                        tags
                    )
        
        # Evaluate integration
        integration_cases = self.test_cases.get("integration", [])
        if integration_cases:
            import uuid
            report = EvaluationReport(
                report_id=f"integration_{str(uuid.uuid4())[:8]}",
                started_at=datetime.now()
            )
            
            for case in integration_cases:
                start_time = time.time()
                error = None
                actual_output = None
                passed = False
                
                try:
                    if case.case_id == "integration_001":
                        actual_output = orchestrator.run_trading_research(case.input_data)
                    elif case.case_id == "integration_002":
                        actual_output = orchestrator.run_parallel_comparison(**case.input_data)
                    
                    passed = case.validate(actual_output)
                except Exception as e:
                    error = str(e)
                
                duration_ms = (time.time() - start_time) * 1000
                
                result = EvaluationResult(
                    case_id=case.case_id,
                    passed=passed,
                    duration_ms=duration_ms,
                    actual_output=actual_output,
                    error=error
                )
                report.add_result(result)
            
            report.finalize()
            reports["integration"] = report
        
        return reports
    
    def get_benchmark_results(self) -> Dict:
        """Get aggregated benchmark results from all evaluations."""
        if not self.reports:
            return {"message": "No evaluations run yet"}
        
        total_cases = sum(r.summary.get("total_cases", 0) for r in self.reports)
        total_passed = sum(r.summary.get("passed", 0) for r in self.reports)
        all_durations = []
        
        for report in self.reports:
            all_durations.extend([r.duration_ms for r in report.results])
        
        return {
            "total_evaluations": len(self.reports),
            "total_cases": total_cases,
            "total_passed": total_passed,
            "overall_pass_rate": total_passed / total_cases * 100 if total_cases > 0 else 0,
            "avg_case_duration_ms": sum(all_durations) / len(all_durations) if all_durations else 0,
            "reports": [r.to_dict() for r in self.reports[-5:]]  # Last 5 reports
        }


class PerformanceBenchmark:
    """
    Benchmark agent performance metrics.
    """
    
    def __init__(self):
        self.benchmarks: List[Dict] = []
    
    def benchmark_latency(
        self,
        fn: Callable,
        args: tuple = (),
        kwargs: dict = None,
        iterations: int = 10
    ) -> Dict:
        """Benchmark function latency over multiple iterations."""
        kwargs = kwargs or {}
        durations = []
        errors = 0
        
        for _ in range(iterations):
            start = time.time()
            try:
                fn(*args, **kwargs)
            except:
                errors += 1
            durations.append((time.time() - start) * 1000)
        
        result = {
            "iterations": iterations,
            "errors": errors,
            "avg_ms": sum(durations) / len(durations),
            "min_ms": min(durations),
            "max_ms": max(durations),
            "p50_ms": sorted(durations)[len(durations) // 2],
            "p95_ms": sorted(durations)[int(len(durations) * 0.95)]
        }
        
        self.benchmarks.append({
            "type": "latency",
            "timestamp": datetime.now().isoformat(),
            "result": result
        })
        
        return result
    
    def benchmark_throughput(
        self,
        fn: Callable,
        args: tuple = (),
        kwargs: dict = None,
        duration_seconds: float = 10.0
    ) -> Dict:
        """Benchmark function throughput over a time period."""
        kwargs = kwargs or {}
        count = 0
        errors = 0
        start = time.time()
        
        while time.time() - start < duration_seconds:
            try:
                fn(*args, **kwargs)
                count += 1
            except:
                errors += 1
        
        elapsed = time.time() - start
        
        result = {
            "duration_seconds": elapsed,
            "total_calls": count,
            "errors": errors,
            "calls_per_second": count / elapsed,
            "success_rate": (count - errors) / count * 100 if count > 0 else 0
        }
        
        self.benchmarks.append({
            "type": "throughput",
            "timestamp": datetime.now().isoformat(),
            "result": result
        })
        
        return result
    
    def get_all_benchmarks(self) -> List[Dict]:
        return self.benchmarks
