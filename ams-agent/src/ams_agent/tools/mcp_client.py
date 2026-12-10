"""The agent's read tools from the HR MCP server, instead of our code.

In:  TOOLS_FROM_MCP on, and the server running at MCP_URL (--http).
Out: read_tools_from_mcp(): the server's tools, as LangChain tools our
     agent runs like its own; each call carries the asker's login token.

How: the MCP SDK's own client: list the tools once (with the agent's
token), then send each call with the signed-in person's token, from
the same trusted context our own tools read.

Watch out: langchain-mcp-adapters would do this, but it needs MCP SDK
1.x (we have 2.x). Our agent runs sync, so each call gets its own
event loop.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx2
import mcp_types as types
from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, StructuredTool
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from ams_agent.config import MCP_AGENT_TOKEN, MCP_CALL_TIMEOUT, MCP_URL
from ams_agent.context import Context


def bearer(token: str) -> dict[str, str]:
    """The HTTP header that carries a login token (dev: an employee ID)."""
    return {"Authorization": f"Bearer {token}"}


@asynccontextmanager
async def session(token: str) -> AsyncIterator[ClientSession]:
    """An MCP session with the server, logged in with `token`."""
    async with (
        httpx2.AsyncClient(headers=bearer(token),
                           timeout=MCP_CALL_TIMEOUT) as http,
        streamable_http_client(MCP_URL, http_client=http) as (read, write),
        ClientSession(read, write) as mcp,
    ):
        await mcp.initialize()
        yield mcp


async def list_tools() -> list[types.Tool]:
    """The server's tool cards: names, descriptions, inputs."""
    async with session(MCP_AGENT_TOKEN) as mcp:
        return (await mcp.list_tools()).tools


async def call_tool(token: str, name: str, arguments: dict) -> str:
    """One tool call; its text, error or not, is what the model reads."""
    async with session(token) as mcp:
        result = await mcp.call_tool(name, arguments)
    return "".join(part.text for part in result.content
                   if isinstance(part, types.TextContent))


def as_langchain_tool(card: types.Tool) -> BaseTool:
    """A tool card as a LangChain tool. The model sees the card; the
    runtime (who is asking) is added by LangChain, as for our own."""
    def run(runtime: ToolRuntime[Context], **arguments) -> str:
        token = runtime.context.employee_id
        return asyncio.run(call_tool(token, card.name, arguments))

    return StructuredTool(name=card.name, description=card.description or "",
                          args_schema=card.input_schema, func=run)


def read_tools_from_mcp() -> list[BaseTool]:
    """The HR MCP server's tools, ready for our agent (an error if the
    server isn't running)."""
    return [as_langchain_tool(card) for card in asyncio.run(list_tools())]
