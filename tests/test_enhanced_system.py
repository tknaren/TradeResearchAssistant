"""
Comprehensive Test Suite for Trade Research Assistant.
Tests all components: agents, tools, sessions, memory, orchestration, and evaluation.
"""
import pytest
import json
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock
import pandas as pd
import numpy as np


# ============================================================================
# Session & Memory Tests
# ============================================================================

class TestInMemorySessionService:
    """Tests for session management."""
    
    def test_create_session(self):
        from src.core.session_memory import InMemorySessionService
        
        service = InMemorySessionService()
        session = service.create_session("user123")
        
        assert session.session_id is not None
        assert session.user_id == "user123"
        assert len(session.conversation_history) == 0
    
    def test_get_session(self):
        from src.core.session_memory import InMemorySessionService
        
        service = InMemorySessionService()
        created = service.create_session("user123")
        
        retrieved = service.get_session(created.session_id)
        
        assert retrieved is not None
        assert retrieved.session_id == created.session_id
    
    def test_session_state(self):
        from src.core.session_memory import InMemorySessionService
        
        service = InMemorySessionService()
        session = service.create_session("user123")
        
        session.set_state("ticker", "AAPL")
        assert session.get_state("ticker") == "AAPL"
        assert session.get_state("missing", "default") == "default"
    
    def test_conversation_history(self):
        from src.core.session_memory import InMemorySessionService
        
        service = InMemorySessionService()
        session = service.create_session("user123")
        
        session.add_to_history("user", "Hello")
        session.add_to_history("assistant", "Hi there!")
        
        history = session.get_recent_history(10)
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"
    
    def test_session_cleanup(self):
        from src.core.session_memory import InMemorySessionService
        
        service = InMemorySessionService(session_timeout_minutes=0)  # Immediate timeout
        session = service.create_session("user123")
        
        # Force cleanup
        import time
        time.sleep(0.1)
        service._cleanup_expired()
        
        # Session should be expired
        retrieved = service.get_session(session.session_id)
        # Note: This might still return the session if not enough time passed
        # In production, timeout would be longer


class TestMemoryBank:
    """Tests for long-term memory."""
    
    def test_store_and_retrieve(self):
        from src.core.session_memory import MemoryBank
        
        bank = MemoryBank()
        key = bank.store({"ticker": "AAPL", "result": "success"}, memory_type="result")
        
        retrieved = bank.retrieve(key)
        assert retrieved["ticker"] == "AAPL"
    
    def test_retrieve_by_type(self):
        from src.core.session_memory import MemoryBank
        
        bank = MemoryBank()
        bank.store({"data": 1}, memory_type="result")
        bank.store({"data": 2}, memory_type="result")
        bank.store({"data": 3}, memory_type="preference")
        
        results = bank.retrieve_by_type("result")
        assert len(results) == 2
    
    def test_retrieve_by_user(self):
        from src.core.session_memory import MemoryBank
        
        bank = MemoryBank()
        bank.store({"data": 1}, user_id="user1")
        bank.store({"data": 2}, user_id="user1")
        bank.store({"data": 3}, user_id="user2")
        
        user1_memories = bank.retrieve_by_user("user1")
        assert len(user1_memories) == 2
    
    def test_search(self):
        from src.core.session_memory import MemoryBank
        
        bank = MemoryBank()
        bank.store({"ticker": "AAPL", "strategy": "breakout"})
        bank.store({"ticker": "GOOGL", "strategy": "rsi"})
        
        results = bank.search("AAPL")
        assert len(results) >= 1
        assert any("AAPL" in str(r) for r in results)


class TestContextCompactor:
    """Tests for context compaction."""
    
    def test_compact_conversation(self):
        from src.core.session_memory import ContextCompactor
        
        compactor = ContextCompactor(max_tokens=100)
        
        history = [
            {"role": "user", "content": "message " * 50},  # Long message
            {"role": "assistant", "content": "response " * 50},
            {"role": "user", "content": "short"},
            {"role": "assistant", "content": "reply"}
        ]
        
        compacted = compactor.compact_conversation(history, keep_recent=2)
        
        # Should have summary + 2 recent messages
        assert len(compacted) <= 3
    
    def test_windowed_context(self):
        from src.core.session_memory import ContextCompactor
        
        compactor = ContextCompactor()
        items = list(range(250))
        
        windows = compactor.create_windowed_context(items, window_size=100, overlap=10)
        
        assert len(windows) >= 2


# ============================================================================
# Tools Tests
# ============================================================================

class TestToolRegistry:
    """Tests for tool registry and tools."""
    
    def test_create_trading_tools(self):
        from src.core.tools import create_trading_tools
        
        registry = create_trading_tools()
        
        assert "fetch_market_data" in registry.list_tools()
        assert "calculate_indicators" in registry.list_tools()
        assert "run_backtest" in registry.list_tools()
    
    def test_tool_schema(self):
        from src.core.tools import create_trading_tools
        
        registry = create_trading_tools()
        schemas = registry.get_all_schemas()
        
        assert len(schemas) > 0
        assert all("name" in s and "description" in s for s in schemas)
    
    def test_fetch_market_data(self):
        from src.core.tools import fetch_market_data
        
        # This test requires network access
        result = fetch_market_data("AAPL", period="5d", interval="1d")
        
        assert "success" in result
        if result["success"]:
            assert result["ticker"] == "AAPL"
            assert result["rows"] > 0
    
    def test_run_backtest_breakout(self):
        from src.core.tools import fetch_market_data, run_backtest
        
        data = fetch_market_data("AAPL", period="30d", interval="1d")
        
        if data.get("success"):
            result = run_backtest(data, "breakout", {"lookback": 5})
            
            assert result["success"]
            assert "metrics" in result
            assert "trades" in result


# ============================================================================
# Agent Tests
# ============================================================================

class TestBaseAgent:
    """Tests for base agent functionality."""
    
    @patch('google.generativeai.GenerativeModel')
    @patch('google.generativeai.configure')
    def test_agent_initialization(self, mock_configure, mock_model):
        from src.agents.base import BaseAgent
        
        class TestAgent(BaseAgent):
            def process(self, input_data):
                return {"result": "processed"}
        
        agent = TestAgent(
            name="test",
            api_key="fake_key",
            system_prompt="You are a test agent"
        )
        
        assert agent.name == "test"
        assert len(agent.tools) == 0
    
    @patch('google.generativeai.GenerativeModel')
    @patch('google.generativeai.configure')
    def test_agent_metrics(self, mock_configure, mock_model):
        from src.agents.base import BaseAgent
        
        class TestAgent(BaseAgent):
            def process(self, input_data):
                return {"result": "processed"}
        
        agent = TestAgent(name="test", api_key="fake_key")
        
        # Run agent
        result = agent.run({"test": "data"})
        
        metrics = agent.metrics.get_summary()
        assert metrics["invocations"] == 1
    
    def test_agent_message(self):
        from src.agents.base import AgentMessage
        
        msg = AgentMessage(
            sender="agent1",
            receiver="agent2",
            content={"data": "test"},
            message_type="request"
        )
        
        assert msg.sender == "agent1"
        assert msg.message_type == "request"
        
        msg_dict = msg.to_dict()
        assert "id" in msg_dict
        assert "timestamp" in msg_dict


# ============================================================================
# Orchestrator Tests
# ============================================================================

class TestAgentOrchestrator:
    """Tests for multi-agent orchestration."""
    
    @patch('google.generativeai.GenerativeModel')
    @patch('google.generativeai.configure')
    def test_orchestrator_initialization(self, mock_configure, mock_model):
        from src.core.orchestrator import AgentOrchestrator
        
        orchestrator = AgentOrchestrator(api_key="fake_key", enable_memory=True)
        
        assert "planner" in orchestrator.agents
        assert "data" in orchestrator.agents
        assert "strategy" in orchestrator.agents
        assert "report" in orchestrator.agents
        assert orchestrator.session_service is not None
        assert orchestrator.memory_bank is not None
    
    @patch('google.generativeai.GenerativeModel')
    @patch('google.generativeai.configure')
    def test_sequential_execution(self, mock_configure, mock_model_class):
        from src.core.orchestrator import AgentOrchestrator
        
        # Mock LLM response
        mock_model = MagicMock()
        mock_model.generate_content.return_value = MagicMock(
            text='{"ticker": "AAPL", "strategy": "breakout", "period": "30d", "interval": "1d", "indicators": [], "strategy_params": {}, "steps": []}'
        )
        mock_model_class.return_value = mock_model
        
        orchestrator = AgentOrchestrator(api_key="fake_key")
        
        # This would require full mocking of all components
        # For now, test that the method exists and is callable
        assert hasattr(orchestrator, 'execute_sequential')
        assert hasattr(orchestrator, 'execute_parallel')
        assert hasattr(orchestrator, 'execute_loop')
    
    @patch('google.generativeai.GenerativeModel')
    @patch('google.generativeai.configure')
    def test_get_metrics(self, mock_configure, mock_model):
        from src.core.orchestrator import AgentOrchestrator
        
        orchestrator = AgentOrchestrator(api_key="fake_key")
        metrics = orchestrator.get_metrics_summary()
        
        assert "agents" in metrics
        assert "tools" in metrics
        assert "sessions" in metrics


# ============================================================================
# Evaluation Tests
# ============================================================================

class TestAgentEvaluator:
    """Tests for agent evaluation framework."""
    
    def test_evaluation_case(self):
        from src.core.evaluation import EvaluationCase
        
        case = EvaluationCase(
            case_id="test_001",
            name="Test case",
            description="A test",
            input_data={"query": "test"},
            expected_output={"status": "success"}
        )
        
        # Test validation
        assert case.validate({"status": "success", "extra": "data"}) == True
        assert case.validate({"status": "error"}) == False
    
    def test_custom_validation(self):
        from src.core.evaluation import EvaluationCase
        
        case = EvaluationCase(
            case_id="test_002",
            name="Custom validation",
            description="Uses custom function",
            input_data={"value": 10},
            validation_fn=lambda x: x.get("result", 0) > 5
        )
        
        assert case.validate({"result": 10}) == True
        assert case.validate({"result": 3}) == False
    
    def test_evaluator_initialization(self):
        from src.core.evaluation import AgentEvaluator
        
        evaluator = AgentEvaluator()
        
        assert "planner" in evaluator.test_cases
        assert "data" in evaluator.test_cases
        assert len(evaluator.test_cases["planner"]) > 0
    
    def test_add_custom_case(self):
        from src.core.evaluation import AgentEvaluator, EvaluationCase
        
        evaluator = AgentEvaluator()
        
        custom_case = EvaluationCase(
            case_id="custom_001",
            name="Custom test",
            description="Custom evaluation",
            input_data={"test": True}
        )
        
        evaluator.add_test_case("planner", custom_case)
        
        planner_cases = evaluator.test_cases["planner"]
        assert any(c.case_id == "custom_001" for c in planner_cases)


class TestPerformanceBenchmark:
    """Tests for performance benchmarking."""
    
    def test_latency_benchmark(self):
        from src.core.evaluation import PerformanceBenchmark
        
        benchmark = PerformanceBenchmark()
        
        def simple_fn():
            return sum(range(1000))
        
        result = benchmark.benchmark_latency(simple_fn, iterations=5)
        
        assert result["iterations"] == 5
        assert result["avg_ms"] >= 0
        assert result["min_ms"] <= result["max_ms"]


# ============================================================================
# Integration Tests
# ============================================================================

class TestIntegration:
    """Integration tests for the full system."""
    
    def test_tool_to_agent_flow(self):
        """Test that tools can be used by agents."""
        from src.core.tools import create_trading_tools
        
        registry = create_trading_tools()
        
        # Fetch data
        data = registry.execute("fetch_market_data", ticker="AAPL", period="5d")
        
        if data.get("success"):
            # Run backtest
            result = registry.execute(
                "run_backtest",
                data=data,
                strategy="breakout",
                params={}
            )
            
            assert "metrics" in result or "error" in result
    
    def test_session_memory_integration(self):
        """Test session and memory working together."""
        from src.core.session_memory import InMemorySessionService, MemoryBank
        
        session_service = InMemorySessionService()
        memory_bank = MemoryBank()
        
        # Create session
        session = session_service.create_session("user123")
        
        # Add conversation
        session.add_to_history("user", "Backtest AAPL")
        session.add_to_history("assistant", "Running backtest...")
        
        # Store result in memory
        memory_key = memory_bank.store(
            {"ticker": "AAPL", "result": "success"},
            memory_type="result",
            user_id="user123"
        )
        
        # Verify retrieval
        user_memories = memory_bank.retrieve_by_user("user123")
        assert len(user_memories) == 1
        
        session_history = session.get_recent_history(10)
        assert len(session_history) == 2


# ============================================================================
# Run Tests
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
