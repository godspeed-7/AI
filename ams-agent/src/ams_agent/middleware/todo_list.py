"""A to-do list for HR's department-wide work, such as the year-end review.

In:  every model call; the asker's roles (from sign-in).
Out: for HR, LangChain's write_todos tool and its instructions; the list
     lives in the chat's state ("todos"), so it is saved with the chat.

How: LangChain's TodoListMiddleware; its instructions (about 1,300
tokens with the tool's) are added only when HR asks, and the tool is
HR-only in permissions.TOOL_ROLES, so other questions don't change; a
call to it from anyone else is refused here (checked again, as each tool
does).

Watch out: each call replaces the whole list; two in one turn are refused.
"""

import json

from langchain.agents.middleware import TodoListMiddleware
from langchain.messages import ToolMessage

from ams_agent.middleware.budget import for_hr
from ams_agent.permissions import NOT_ALLOWED


class HrTodoList(TodoListMiddleware):
    """The to-do list, for HR only."""

    def wrap_model_call(self, request, handler):
        if not for_hr(request.runtime):
            return handler(request)
        return super().wrap_model_call(request, handler)

    async def awrap_model_call(self, request, handler):
        if not for_hr(request.runtime):
            return await handler(request)
        return await super().awrap_model_call(request, handler)

    def _refused(self, request) -> ToolMessage | None:
        """The tool isn't offered to others; if called anyway, refused."""
        call = request.tool_call
        if call["name"] != "write_todos" or for_hr(request.runtime):
            return None
        return ToolMessage(json.dumps({"error": NOT_ALLOWED}),
                           tool_call_id=call["id"], name=call["name"],
                           status="error")

    def wrap_tool_call(self, request, handler):
        return self._refused(request) or handler(request)

    async def awrap_tool_call(self, request, handler):
        return self._refused(request) or await handler(request)
