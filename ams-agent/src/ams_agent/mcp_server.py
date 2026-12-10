"""Our read tools as an MCP server: for outside apps (Claude Code,
Cursor), and for our own agent when TOOLS_FROM_MCP is on.

In:  stdio, started by an app on this laptop: AMS_EMPLOYEE_ID says who
     is asking. --http, one service at MCP_URL: each request's login
     token says who.
Out: each tool's reply as text: the same JSON our agent's model reads.

How: READ_TOOLS with their own names, descriptions and inputs; each
call runs with the asker's Context, so permissions.py checks it as in
the app.

Watch out: read tools only (booking needs our Confirm pause). --http
takes dev tokens (DevTokens), like the app's dev sign-in: local only.

Usage: AMS_EMPLOYEE_ID=AMS-1015 uv run python -m ams_agent.mcp_server
       uv run python -m ams_agent.mcp_server --http
"""

import json
import logging
import os
import sys

import anyio
import mcp_types as types
import uvicorn
from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.context import ServerRequestContext
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from pydantic import ValidationError

from ams_agent.config import MCP_AGENT_TOKEN, MCP_PORT, MCP_URL
from ams_agent.context import Context, asker_facts, context_for
from ams_agent.permissions import may_use
from ams_agent.prompts import MCP_INSTRUCTIONS
from ams_agent.tools.policy_search import warm_up
from ams_agent.tools.records import READ_TOOLS

log = logging.getLogger(__name__)

# Hints for the app: the tools only read, and only our own data.
READ_ONLY = types.ToolAnnotations(read_only_hint=True,
                                  open_world_hint=False)
# An unexpected failure: never a stack trace or SQL; details go to the
# log (stderr).
CANT_RUN = ("{name} couldn't run (a system problem, not the question)."
            " Say that this part couldn't be checked right now.")
NO_ONE = "No one is signed in: send the person's login token."


class DevTokens:
    """Checks each --http request's login token. Dev tokens: an employee
    ID is that person's token; MCP_AGENT_TOKEN is the agent's own. In
    production: a token signed by the company login, checked here."""

    async def verify_token(self, token: str) -> AccessToken | None:
        if token == MCP_AGENT_TOKEN:  # no person: may list, not run
            return AccessToken(token=token, client_id=MCP_AGENT_TOKEN,
                               scopes=[])
        try:
            person = context_for(token)
        except LookupError:
            return None  # the request gets 401
        return AccessToken(token=token, client_id=MCP_AGENT_TOKEN,
                           scopes=[], subject=person.employee_id)


def describe(tool: BaseTool) -> types.Tool:
    """A tool as the app sees it: what our model sees (name, description,
    inputs), never `runtime`."""
    return types.Tool(name=tool.name, description=tool.description,
                      input_schema=tool.tool_call_schema.model_json_schema(),
                      annotations=READ_ONLY)


def reply(text: str, error: bool = False) -> types.CallToolResult:
    """A tool's result as the app gets it: one text part."""
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text)], is_error=error)


def run_tool(tool: BaseTool, arguments: dict,
             context: Context) -> types.CallToolResult:
    """Run one tool for the signed-in person, as our agent does."""
    runtime = ToolRuntime(state={}, context=context, config={},
                          stream_writer=lambda _: None, tool_call_id=None,
                          store=None)
    try:
        # Ours last: a "runtime" sent by the app can't replace it.
        output = tool.invoke({**arguments, "runtime": runtime})
    except ValidationError as error:  # a bad input: the model can fix it
        return reply(str(error), error=True)
    except Exception:  # one tool failing must not stop the server
        log.exception("tool %s failed", tool.name)
        return reply(CANT_RUN.format(name=tool.name), error=True)
    return reply(output if isinstance(output, str) else json.dumps(output))


def offered(context: Context | None) -> dict[str, BaseTool]:
    """The tools this person's roles may use (as offer_by_role does for
    our model); every read tool when no person is known (listing)."""
    return {t.name: t for t in READ_TOOLS
            if context is None or may_use(context, t.name)}


def build_server(person: Context | None = None) -> Server:
    """person: the one asker (stdio). None (--http): each request's
    token says who."""

    def asker() -> Context | None:
        if person is not None:
            return person
        token = get_access_token()  # checked by DevTokens already
        return context_for(token.subject) if token and token.subject else None

    async def list_tools(ctx: ServerRequestContext,
                         params: types.PaginatedRequestParams | None,
                         ) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[describe(t) for t in offered(asker()).values()])

    async def call_tool(ctx: ServerRequestContext,
                        params: types.CallToolRequestParams,
                        ) -> types.CallToolResult:
        context = asker()
        if context is None:
            return reply(NO_ONE, error=True)
        tool = offered(context).get(params.name)
        if tool is None:
            return reply(f"Unknown tool: {params.name}", error=True)
        # The tools are blocking code: a worker thread runs them, so the
        # server keeps answering meanwhile.
        return await anyio.to_thread.run_sync(
            run_tool, tool, params.arguments or {}, context)

    who = (asker_facts(person) if person else
           "the person whose login token comes with each request")
    return Server("ams-agent", version="0.1.0",
                  instructions=MCP_INSTRUCTIONS.format(asker=who),
                  on_list_tools=list_tools, on_call_tool=call_tool)


async def serve_stdio(server: Server) -> None:
    """Answer the app over stdin / stdout until it disconnects."""
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def serve_http() -> None:
    """One service for everyone at MCP_URL; each request must carry a
    login token. Stateless: every request stands alone, with its own."""
    try:
        warm_up()  # the reranker loads now, not in the first search
    # The search may be down (Qdrant, Ollama); the record tools still work.
    except Exception as e:  # noqa: BLE001
        log.warning("handbook search not ready (%s)", type(e).__name__)
    app = build_server().streamable_http_app(
        stateless_http=True, json_response=True, host="127.0.0.1",
        token_verifier=DevTokens(),
        # Dev tokens name no audience; a real verifier checks it.
        auth=AuthSettings(issuer_url=MCP_URL, resource_server_url=MCP_URL,
                          validate_token_resource=False))
    uvicorn.run(app, host="127.0.0.1", port=MCP_PORT, log_level="warning")


def main() -> None:
    # Logs go to stderr: on stdio, stdout carries the MCP messages.
    logging.basicConfig(level=logging.WARNING)
    if "--http" in sys.argv[1:]:
        serve_http()
        return
    employee_id = os.environ.get("AMS_EMPLOYEE_ID", "").strip().upper()
    try:
        person = context_for(employee_id)
    except LookupError:
        sys.exit(f"No employee with the ID {employee_id!r}: set"
                 " AMS_EMPLOYEE_ID to who is asking, e.g. AMS-1015.")
    anyio.run(serve_stdio, build_server(person))


if __name__ == "__main__":
    main()
