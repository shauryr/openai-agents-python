from __future__ import annotations

from collections import defaultdict
from typing import Any

import pytest
from openai.types.responses import ResponseCodeInterpreterToolCall, ResponseFileSearchToolCall
from openai.types.responses.response_code_interpreter_tool_call import OutputLogs
from openai.types.responses.response_output_item import ImageGenerationCall, McpCall
from openai.types.responses.tool_param import CodeInterpreter, ImageGeneration, Mcp

from agents import (
    Agent,
    AgentHooks,
    CodeInterpreterTool,
    FileSearchTool,
    HostedMCPTool,
    ImageGenerationTool,
    RunContextWrapper,
    Runner,
    TContext,
    Tool,
)

from .fake_model import FakeModel
from .test_responses import get_text_message


class HostedToolHooksForTests(AgentHooks):
    def __init__(self):
        self.events: dict[str, int] = defaultdict(int)
        self.tool_names: list[str] = []
        self.tool_results: list[str] = []

    def reset(self):
        self.events.clear()
        self.tool_names.clear()
        self.tool_results.clear()

    async def on_start(self, context: RunContextWrapper[TContext], agent: Agent[TContext]) -> None:
        self.events["on_start"] += 1

    async def on_end(
        self,
        context: RunContextWrapper[TContext],
        agent: Agent[TContext],
        output: Any,
    ) -> None:
        self.events["on_end"] += 1

    async def on_tool_start(
        self,
        context: RunContextWrapper[TContext],
        agent: Agent[TContext],
        tool: Tool,
    ) -> None:
        self.events["on_tool_start"] += 1
        self.tool_names.append(tool.name)

    async def on_tool_end(
        self,
        context: RunContextWrapper[TContext],
        agent: Agent[TContext],
        tool: Tool,
        result: str,
    ) -> None:
        self.events["on_tool_end"] += 1
        self.tool_results.append(result)


def get_code_interpreter_tool_call(
    code: str = "print('hello')", outputs: list[Any] | None = None
) -> ResponseCodeInterpreterToolCall:
    """Create a code interpreter tool call for testing."""
    return ResponseCodeInterpreterToolCall(
        id="code_1",
        type="code_interpreter_call",
        code=code,
        container_id="container_1",
        outputs=outputs or [OutputLogs(type="logs", logs="hello\n")],
        status="completed",
    )


def get_file_search_tool_call(query: str = "test query") -> ResponseFileSearchToolCall:
    """Create a file search tool call for testing."""
    return ResponseFileSearchToolCall(
        id="file_search_1",
        type="file_search_call",
        queries=[query],
        status="completed",
        results=[],  # Empty results for simplicity
    )


def get_mcp_tool_call(
    name: str = "test_tool",
    server_label: str = "test_server",
    output: str | None = "MCP result",
) -> McpCall:
    """Create an MCP tool call for testing."""
    return McpCall(
        id="mcp_1",
        type="mcp_call",
        name=name,
        server_label=server_label,
        arguments='{"arg": "value"}',
        output=output,
        status="completed",
        approval_request_id=None,
        error=None,
    )


def get_image_generation_call(result: str | None = "image_url") -> ImageGenerationCall:
    """Create an image generation call for testing."""
    return ImageGenerationCall(
        id="image_1",
        type="image_generation_call",
        result=result,
        status="completed",
    )


@pytest.mark.asyncio
async def test_code_interpreter_tool_hooks():
    """Test that hooks are triggered for CodeInterpreterTool."""
    hooks = HostedToolHooksForTests()
    model = FakeModel()

    code_interpreter_tool = CodeInterpreterTool(
        tool_config=CodeInterpreter(type="code_interpreter", container="test_container")
    )

    agent = Agent(
        name="test_agent",
        model=model,
        tools=[code_interpreter_tool],
        hooks=hooks,
    )

    # Set up model to return a code interpreter tool call
    model.add_multiple_turn_outputs(
        [
            [get_code_interpreter_tool_call(code="print('test')")],
            [get_text_message("done")],
        ]
    )

    await Runner.run(agent, input="Run some code")

    # Verify hooks were called
    assert hooks.events["on_start"] == 1, f"Expected on_start=1, got {hooks.events}"
    assert hooks.events["on_tool_start"] == 1, f"Expected on_tool_start=1, got {hooks.events}"
    assert hooks.events["on_tool_end"] == 1, f"Expected on_tool_end=1, got {hooks.events}"
    assert hooks.events["on_end"] == 1, f"Expected on_end=1, got {hooks.events}"

    # Verify tool name
    assert hooks.tool_names == ["code_interpreter"], (
        f"Expected code_interpreter, got {hooks.tool_names}"
    )

    # Verify result was captured
    assert len(hooks.tool_results) == 1, f"Expected 1 result, got {len(hooks.tool_results)}"
    assert "OutputLogs" in hooks.tool_results[0] or "hello" in hooks.tool_results[0]


@pytest.mark.asyncio
async def test_file_search_tool_hooks():
    """Test that hooks are triggered for FileSearchTool."""
    hooks = HostedToolHooksForTests()
    model = FakeModel()

    file_search_tool = FileSearchTool(vector_store_ids=["vs_123"])

    agent = Agent(
        name="test_agent",
        model=model,
        tools=[file_search_tool],
        hooks=hooks,
    )

    # Set up model to return a file search tool call
    model.add_multiple_turn_outputs(
        [
            [get_file_search_tool_call(query="search for documents")],
            [get_text_message("done")],
        ]
    )

    await Runner.run(agent, input="Search files")

    # Verify hooks were called
    assert hooks.events["on_start"] == 1
    assert hooks.events["on_tool_start"] == 1
    assert hooks.events["on_tool_end"] == 1
    assert hooks.events["on_end"] == 1

    # Verify tool name
    assert hooks.tool_names == ["file_search"]

    # Verify result was captured
    assert len(hooks.tool_results) == 1


@pytest.mark.asyncio
async def test_mcp_tool_hooks():
    """Test that hooks are triggered for HostedMCPTool."""
    hooks = HostedToolHooksForTests()
    model = FakeModel()

    mcp_tool = HostedMCPTool(
        tool_config=Mcp(
            type="mcp", server_label="test_server", server_url="https://example.com/mcp"
        )
    )

    agent = Agent(
        name="test_agent",
        model=model,
        tools=[mcp_tool],
        hooks=hooks,
    )

    # Set up model to return an MCP tool call
    model.add_multiple_turn_outputs(
        [
            [get_mcp_tool_call(name="get_data", server_label="test_server", output="data result")],
            [get_text_message("done")],
        ]
    )

    await Runner.run(agent, input="Get data from MCP")

    # Verify hooks were called
    assert hooks.events["on_start"] == 1
    assert hooks.events["on_tool_start"] == 1
    assert hooks.events["on_tool_end"] == 1
    assert hooks.events["on_end"] == 1

    # Verify tool name
    assert hooks.tool_names == ["hosted_mcp"]

    # Verify result was captured
    assert len(hooks.tool_results) == 1
    assert "data result" in hooks.tool_results[0]


@pytest.mark.asyncio
async def test_image_generation_tool_hooks():
    """Test that hooks are triggered for ImageGenerationTool."""
    hooks = HostedToolHooksForTests()
    model = FakeModel()

    image_gen_tool = ImageGenerationTool(tool_config=ImageGeneration(type="image_generation"))

    agent = Agent(
        name="test_agent",
        model=model,
        tools=[image_gen_tool],
        hooks=hooks,
    )

    # Set up model to return an image generation call
    model.add_multiple_turn_outputs(
        [
            [get_image_generation_call(result="https://example.com/image.png")],
            [get_text_message("done")],
        ]
    )

    await Runner.run(agent, input="Generate an image")

    # Verify hooks were called
    assert hooks.events["on_start"] == 1
    assert hooks.events["on_tool_start"] == 1
    assert hooks.events["on_tool_end"] == 1
    assert hooks.events["on_end"] == 1

    # Verify tool name
    assert hooks.tool_names == ["image_generation"]

    # Verify result was captured
    assert len(hooks.tool_results) == 1
    assert "https://example.com/image.png" in hooks.tool_results[0]


@pytest.mark.asyncio
async def test_multiple_hosted_tools_hooks():
    """Test that hooks are triggered for multiple hosted tools in one response."""
    hooks = HostedToolHooksForTests()
    model = FakeModel()

    code_interpreter_tool = CodeInterpreterTool(
        tool_config=CodeInterpreter(type="code_interpreter", container="test_container")
    )
    file_search_tool = FileSearchTool(vector_store_ids=["vs_123"])

    agent = Agent(
        name="test_agent",
        model=model,
        tools=[code_interpreter_tool, file_search_tool],
        hooks=hooks,
    )

    # Set up model to return multiple hosted tool calls
    model.add_multiple_turn_outputs(
        [
            [
                get_code_interpreter_tool_call(code="print('test')"),
                get_file_search_tool_call(query="search query"),
            ],
            [get_text_message("done")],
        ]
    )

    await Runner.run(agent, input="Use multiple tools")

    # Verify hooks were called for both tools
    assert hooks.events["on_start"] == 1
    assert hooks.events["on_tool_start"] == 2, f"Expected 2 tool_start, got {hooks.events}"
    assert hooks.events["on_tool_end"] == 2, f"Expected 2 tool_end, got {hooks.events}"
    assert hooks.events["on_end"] == 1

    # Verify both tool names were captured
    assert set(hooks.tool_names) == {"code_interpreter", "file_search"}

    # Verify both results were captured
    assert len(hooks.tool_results) == 2


@pytest.mark.asyncio
async def test_streamed_hosted_tool_hooks():
    """Test that hooks work correctly with streaming."""
    hooks = HostedToolHooksForTests()
    model = FakeModel()

    code_interpreter_tool = CodeInterpreterTool(
        tool_config=CodeInterpreter(type="code_interpreter", container="test_container")
    )

    agent = Agent(
        name="test_agent",
        model=model,
        tools=[code_interpreter_tool],
        hooks=hooks,
    )

    # Set up model to return a code interpreter tool call
    model.add_multiple_turn_outputs(
        [
            [get_code_interpreter_tool_call(code="print('streaming test')")],
            [get_text_message("done")],
        ]
    )

    output = Runner.run_streamed(agent, input="Run code")
    async for _ in output.stream_events():
        pass

    # Verify hooks were called
    assert hooks.events["on_start"] == 1
    assert hooks.events["on_tool_start"] == 1
    assert hooks.events["on_tool_end"] == 1
    assert hooks.events["on_end"] == 1

    # Verify tool name
    assert hooks.tool_names == ["code_interpreter"]
