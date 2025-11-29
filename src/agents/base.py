"""
Base Agent class with LLM integration, logging, and tool support.
Provides foundation for all LLM-powered agents in the system.
"""
import json
import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
import uuid

import google.generativeai as genai

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


@dataclass
class AgentMessage:
    """Message passed between agents in A2A protocol."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    sender: str = ""
    receiver: str = ""
    content: Any = None
    message_type: str = "request"  # request, response, error
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "sender": self.sender,
            "receiver": self.receiver,
            "content": self.content,
            "message_type": self.message_type,
            "timestamp": self.timestamp,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "AgentMessage":
        return cls(**data)


@dataclass
class ToolDefinition:
    """Definition of a tool that can be called by an agent."""
    name: str
    description: str
    parameters: Dict[str, Any]
    function: Callable
    
    def to_gemini_format(self) -> Dict:
        """Convert to Gemini function calling format."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": self.parameters.get("properties", {}),
                "required": self.parameters.get("required", [])
            }
        }


class AgentMetrics:
    """Collect and track agent performance metrics."""
    
    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.invocations = 0
        self.total_latency_ms = 0
        self.errors = 0
        self.llm_calls = 0
        self.llm_tokens_used = 0
        self.tool_calls = {}
        self._start_time = None
    
    def start_invocation(self):
        self._start_time = time.time()
        self.invocations += 1
    
    def end_invocation(self):
        if self._start_time:
            self.total_latency_ms += (time.time() - self._start_time) * 1000
            self._start_time = None
    
    def record_error(self):
        self.errors += 1
    
    def record_llm_call(self, tokens: int = 0):
        self.llm_calls += 1
        self.llm_tokens_used += tokens
    
    def record_tool_call(self, tool_name: str):
        self.tool_calls[tool_name] = self.tool_calls.get(tool_name, 0) + 1
    
    def get_summary(self) -> Dict:
        avg_latency = self.total_latency_ms / self.invocations if self.invocations > 0 else 0
        return {
            "agent_name": self.agent_name,
            "invocations": self.invocations,
            "avg_latency_ms": round(avg_latency, 2),
            "errors": self.errors,
            "error_rate": round(self.errors / self.invocations, 4) if self.invocations > 0 else 0,
            "llm_calls": self.llm_calls,
            "llm_tokens_used": self.llm_tokens_used,
            "tool_calls": self.tool_calls
        }


class BaseAgent(ABC):
    """
    Base class for all LLM-powered agents.
    Provides: LLM integration, tool management, logging, metrics, A2A messaging.
    """
    
    def __init__(
        self,
        name: str,
        api_key: str,
        model_name: str = "gemini-pro",
        system_prompt: str = "",
        tools: Optional[List[ToolDefinition]] = None
    ):
        self.name = name
        self.logger = logging.getLogger(f"agent.{name}")
        self.metrics = AgentMetrics(name)
        
        # Configure Gemini
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
        self.system_prompt = system_prompt
        
        # Tool registry
        self.tools: Dict[str, ToolDefinition] = {}
        if tools:
            for tool in tools:
                self.register_tool(tool)
        
        self.logger.info(f"Agent '{name}' initialized with {len(self.tools)} tools")
    
    def register_tool(self, tool: ToolDefinition):
        """Register a tool for this agent to use."""
        self.tools[tool.name] = tool
        self.logger.debug(f"Registered tool: {tool.name}")
    
    def get_tool_definitions(self) -> List[Dict]:
        """Get all tool definitions in Gemini format."""
        return [tool.to_gemini_format() for tool in self.tools.values()]
    
    def call_tool(self, tool_name: str, **kwargs) -> Any:
        """Execute a registered tool."""
        if tool_name not in self.tools:
            raise ValueError(f"Tool '{tool_name}' not registered")
        
        self.metrics.record_tool_call(tool_name)
        self.logger.info(f"Calling tool: {tool_name} with args: {kwargs}")
        
        try:
            result = self.tools[tool_name].function(**kwargs)
            self.logger.debug(f"Tool {tool_name} returned successfully")
            return result
        except Exception as e:
            self.logger.error(f"Tool {tool_name} failed: {e}")
            raise
    
    def call_llm(self, prompt: str, use_tools: bool = False) -> str:
        """Make an LLM call with optional tool support."""
        self.logger.info(f"LLM call initiated (use_tools={use_tools})")
        
        full_prompt = f"{self.system_prompt}\n\n{prompt}" if self.system_prompt else prompt
        
        try:
            if use_tools and self.tools:
                # Use function calling
                response = self.model.generate_content(
                    full_prompt,
                    tools=[{"function_declarations": self.get_tool_definitions()}]
                )
            else:
                response = self.model.generate_content(full_prompt)
            
            # Estimate tokens (Gemini doesn't always return exact count)
            estimated_tokens = len(full_prompt.split()) + len(response.text.split()) * 2
            self.metrics.record_llm_call(estimated_tokens)
            
            return response.text
        except Exception as e:
            self.logger.error(f"LLM call failed: {e}")
            self.metrics.record_error()
            raise
    
    def call_llm_with_tools(self, prompt: str, max_iterations: int = 5) -> str:
        """
        Make an LLM call that can use tools iteratively (loop agent pattern).
        """
        self.logger.info(f"Starting LLM call with tools (max_iterations={max_iterations})")
        
        full_prompt = f"{self.system_prompt}\n\n{prompt}" if self.system_prompt else prompt
        messages = [{"role": "user", "parts": [full_prompt]}]
        
        for iteration in range(max_iterations):
            self.logger.debug(f"Tool iteration {iteration + 1}/{max_iterations}")
            
            try:
                response = self.model.generate_content(
                    messages,
                    tools=[{"function_declarations": self.get_tool_definitions()}] if self.tools else None
                )
                
                # Check if model wants to call a tool
                if hasattr(response, 'candidates') and response.candidates:
                    candidate = response.candidates[0]
                    if hasattr(candidate.content, 'parts'):
                        for part in candidate.content.parts:
                            if hasattr(part, 'function_call'):
                                # Execute tool call
                                func_call = part.function_call
                                tool_name = func_call.name
                                tool_args = dict(func_call.args) if func_call.args else {}
                                
                                self.logger.info(f"Tool call requested: {tool_name}")
                                tool_result = self.call_tool(tool_name, **tool_args)
                                
                                # Add tool result to conversation
                                messages.append({
                                    "role": "model",
                                    "parts": [part]
                                })
                                messages.append({
                                    "role": "user", 
                                    "parts": [f"Tool '{tool_name}' returned: {json.dumps(tool_result)}"]
                                })
                                continue
                
                # No more tool calls, return final response
                self.metrics.record_llm_call(len(str(messages)))
                return response.text
                
            except Exception as e:
                self.logger.error(f"Iteration {iteration + 1} failed: {e}")
                self.metrics.record_error()
                if iteration == max_iterations - 1:
                    raise
        
        return "Max iterations reached without final response"
    
    def send_message(self, receiver: str, content: Any, msg_type: str = "request") -> AgentMessage:
        """Send a message to another agent (A2A protocol)."""
        message = AgentMessage(
            sender=self.name,
            receiver=receiver,
            content=content,
            message_type=msg_type
        )
        self.logger.info(f"Sending {msg_type} to {receiver}: {message.id}")
        return message
    
    def receive_message(self, message: AgentMessage) -> AgentMessage:
        """Process a received message and return response."""
        self.logger.info(f"Received {message.message_type} from {message.sender}: {message.id}")
        
        try:
            result = self.process(message.content)
            return self.send_message(
                receiver=message.sender,
                content=result,
                msg_type="response"
            )
        except Exception as e:
            self.logger.error(f"Error processing message: {e}")
            return self.send_message(
                receiver=message.sender,
                content={"error": str(e)},
                msg_type="error"
            )
    
    @abstractmethod
    def process(self, input_data: Any) -> Any:
        """Process input and return output. Must be implemented by subclasses."""
        pass
    
    def run(self, input_data: Any) -> Any:
        """Execute the agent with metrics tracking."""
        self.metrics.start_invocation()
        try:
            result = self.process(input_data)
            return result
        except Exception as e:
            self.metrics.record_error()
            self.logger.error(f"Agent run failed: {e}")
            raise
        finally:
            self.metrics.end_invocation()
