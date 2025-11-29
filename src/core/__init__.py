"""
Core module for Trade Research Assistant.
Contains orchestration, tools, sessions, memory, and evaluation.
"""
from src.core.tools import Tool, ToolSchema, ToolRegistry, create_trading_tools
from src.core.session_memory import (
    Session,
    InMemorySessionService,
    MemoryBank,
    MemoryEntry,
    ContextCompactor
)
from src.core.orchestrator import AgentOrchestrator, ExecutionTrace
from src.core.evaluation import (
    AgentEvaluator,
    EvaluationCase,
    EvaluationResult,
    EvaluationReport,
    PerformanceBenchmark
)

__all__ = [
    # Tools
    "Tool",
    "ToolSchema", 
    "ToolRegistry",
    "create_trading_tools",
    
    # Session & Memory
    "Session",
    "InMemorySessionService",
    "MemoryBank",
    "MemoryEntry",
    "ContextCompactor",
    
    # Orchestration
    "AgentOrchestrator",
    "ExecutionTrace",
    
    # Evaluation
    "AgentEvaluator",
    "EvaluationCase",
    "EvaluationResult",
    "EvaluationReport",
    "PerformanceBenchmark"
]
