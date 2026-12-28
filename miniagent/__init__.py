"""miniagent — a minimal agent framework.

The agentic loop lives in agent.py; everything else is a tool, a hook,
or a wrapper.

Public API:
    Agent, LLMClient, Memory, Tool, tool
    HookEvent, HookFn, HookPipeline, EventType, AgentResult
    build_structured_prompt, extract_json, parse_structured
    run_python
    verbose_log
    ObservationalMemory
"""

from .agent import Agent, make_agent_tool, make_supervisor_tool
from .events import AgentResult, EventType, HookEvent
from .graph_memory import GraphMemory, graph_injection_hook, graph_memory_hook
from .hooks import HookFn, HookPipeline, handoff_hook
from .llm import LLMClient
from .memory import Memory
from .observation import ObservationalMemory
from .observe import trace_hook, verbose_log
from .orchestrator import (
    HandoffOrchestrator,
    make_abort_marker,
    make_handoff_marker,
    parse_abort,
    parse_handoff,
)
from .sandbox import run_python
from .structured import build_structured_prompt, extract_json, parse_structured
from .tool import Tool, make_handoff_tool, tool

__all__ = [
    "Agent",
    "AgentResult",
    "EventType",
    "GraphMemory",
    "HandoffOrchestrator",
    "HookEvent",
    "HookFn",
    "HookPipeline",
    "LLMClient",
    "Memory",
    "ObservationalMemory",
    "Tool",
    "build_structured_prompt",
    "extract_json",
    "graph_injection_hook",
    "graph_memory_hook",
    "handoff_hook",
    "make_abort_marker",
    "make_agent_tool",
    "make_handoff_marker",
    "make_handoff_tool",
    "make_supervisor_tool",
    "parse_abort",
    "parse_handoff",
    "parse_structured",
    "run_python",
    "tool",
    "trace_hook",
    "verbose_log",
]
