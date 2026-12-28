"""Tool system — turn Python functions into LLM-callable tools.

A function with type hints and a docstring becomes a fully-specified tool:
    - type hints  -> JSON schema (what shapes the LLM may send)
    - docstring   -> descriptions (what the parameters mean)
    - defaults    -> which parameters are optional
"""

import asyncio
import inspect
import json
import re
from collections.abc import Callable
from typing import Any, get_type_hints, overload

_TYPE_MAP = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _python_type_to_json_schema(tp):
    """Map a Python type to a JSON schema fragment.

    Handles plain types (str, int, ...) and generic types like list[str].
    """
    if tp in _TYPE_MAP:
        return {"type": _TYPE_MAP[tp]}
    origin = getattr(tp, "__origin__", None)
    if origin is list:
        args = getattr(tp, "__args__", None)
        if args:
            return {"type": "array", "items": _python_type_to_json_schema(args[0])}
        return {"type": "array"}
    return {"type": "string"}


def _parse_docstring(docstring):
    """Parse a docstring into (description, param_descriptions).

    Convention:
        First line is the description.
        An "Args:" section with "name (type): description" lines.
    """
    if not docstring:
        return "", {}

    lines = docstring.strip().split("\n")
    description = lines[0].strip()
    params = {}
    in_args = False

    for line in lines[1:]:
        stripped = line.strip()
        if stripped.lower().startswith("args:"):
            in_args = True
            continue
        if in_args:
            m = re.match(r"(\w+)\s*(?:\([^)]*\))?\s*:\s*(.+)", stripped)
            if m:
                params[m.group(1)] = m.group(2).strip()
            elif stripped:
                in_args = False

    return description, params


def _build_tool_schema(func):
    """Build an OpenAI-compatible tool definition from a Python function."""
    hints = get_type_hints(func)
    sig = inspect.signature(func)
    doc_description, param_docs = _parse_docstring(func.__doc__)

    properties = {}
    required = []

    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        tp = hints.get(name, str)
        schema = _python_type_to_json_schema(tp)
        if name in param_docs:
            schema["description"] = param_docs[name]
        properties[name] = schema
        if param.default is inspect.Parameter.empty:
            required.append(name)

    return {
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": doc_description or f"Call {func.__name__}",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


class Tool:
    """A callable tool the LLM can invoke: a function plus its schema."""

    def __init__(self, func, name=None, description=None):
        self.func = func
        self.name = name or func.__name__
        self.is_async = inspect.iscoroutinefunction(func)
        self.schema = _build_tool_schema(func)
        if name:
            self.schema["function"]["name"] = name
        if description:
            self.schema["function"]["description"] = description

    def to_openai_schema(self):
        """The JSON schema sent to the LLM."""
        return self.schema

    async def execute(self, *args, **kwargs):
        """Run the tool. Always returns a string (what goes back to the LLM).

        Accepts either a single dict of arguments (execute({"city": "Paris"}))
        or keyword arguments (execute(city="Paris")).
        """
        if len(args) == 1 and isinstance(args[0], dict) and not kwargs:
            kwargs = args[0]
        elif args and not kwargs:
            # Positional form, e.g. run_python("print(1)")
            params = [p.name for p in inspect.signature(self.func).parameters.values()
                      if p.name not in ("self", "cls")
                      and p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                                     inspect.Parameter.POSITIONAL_OR_KEYWORD)]
            if len(args) <= len(params):
                kwargs = dict(zip(params, args, strict=False))
        if self.is_async:
            result = await self.func(**kwargs)
        else:
            result = self.func(**kwargs)
        if isinstance(result, str):
            return result
        if isinstance(result, (dict, list)):
            return json.dumps(result, indent=2, default=str)
        return str(result)

    def __call__(self, *args, **kwargs):
        """Call the tool directly (for your code, not the LLM).

        Accepts a dict of arguments or keyword arguments, like execute().
        If called from inside a running event loop, runs the coroutine in a
        worker thread (you can't asyncio.run() from within a loop).
        """
        try:
            asyncio.get_running_loop()
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, self.execute(*args, **kwargs)).result()
        except RuntimeError:
            return asyncio.run(self.execute(*args, **kwargs))


@overload
def tool(func: Callable[..., Any]) -> Tool: ...


@overload
def tool(func: None = None, *, name: str | None = None,
         description: str | None = None) -> Callable[[Callable[..., Any]], Tool]: ...


def tool(func=None, *, name: str | None = None, description: str | None = None) -> Any:
    """Use as @tool or @tool(name="...", description="...")."""
    if func is not None:
        return Tool(func, name=name, description=description)

    def wrapper(f):
        return Tool(f, name=name, description=description)
    return wrapper


def make_handoff_tool(valid_targets: list | None = None) -> Tool:
    """Create a handoff tool that an agent can call to hand off to another agent.

    Args:
        valid_targets: Optional list of valid agent names. If provided, the
            tool description includes them as valid options (helps the LLM
            pick a valid target). If None, any string is accepted.

    Returns:
        A Tool object that the agent can call.
    """
    if valid_targets:
        targets_str = ", ".join(f"'{t}'" for t in valid_targets)
        description = f"Hand off to another agent. Valid targets: {targets_str}."
    else:
        description = "Hand off to another agent."

    @tool(name="handoff", description=description)
    def handoff(target_agent: str) -> str:
        """Hand off to another agent.

        Args:
            target_agent (str): The agent to hand off to.
        """
        return f"[handoff: {target_agent}]"

    return handoff
