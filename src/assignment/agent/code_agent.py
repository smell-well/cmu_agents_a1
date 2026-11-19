"""The Part 1 coding agent: fix a software issue and submit a git patch."""

from __future__ import annotations

import json
from typing import Any

from assignment.agent.base import (
    DEFAULT_COMPACTION_KEEP_RECENT_STEPS,
    DEFAULT_COMPACTION_MAX_TOKENS,
    Agent,
    format_tool_output
)
from assignment.agent.tools import EXECUTE_TOOL, SEND_MESSAGE_TOOL
from assignment.env import Environment

from assignment.prompts import (
    CODE_AGENT_SYSTEM_PROMPT
)

class CodeAgent(Agent):
    """An agent that fixes a software issue and submits a git patch."""

    def __init__(
        self,
        task: str,
        environment: Environment,
        model: str | None = None,
        logs_save_path: str | None = None,
        step_limit: int = 100,
        skills_path: str | None = None,
        auto_stop_environment: bool = True,
        compact_threshold_tokens: int | None = None,
        compaction_keep_recent_steps: int = DEFAULT_COMPACTION_KEEP_RECENT_STEPS,
        compaction_max_tokens: int = DEFAULT_COMPACTION_MAX_TOKENS,
    ):
        super().__init__(
            environment=environment,
            model=model,
            logs_save_path=logs_save_path,
            step_limit=step_limit,
            skills_path=skills_path,
            auto_stop_environment=auto_stop_environment,
            compact_threshold_tokens=compact_threshold_tokens,
            compaction_keep_recent_steps=compaction_keep_recent_steps,
            compaction_max_tokens=compaction_max_tokens,
        )
        self.task = task
        self.submitted_patch = ""

        # TODO(Part 1.3): Make the `execute` and `send_message` tools available
        # to the agent.
        self.tools.append(EXECUTE_TOOL)
        self.tools.append(SEND_MESSAGE_TOOL)

        # TODO(1.1.b): Construct the system prompt and task_prompt. These
        # should be usable by the `Agent.build_prompt` method.

        self.system_prompt = CODE_AGENT_SYSTEM_PROMPT.render(
            machine=self.env.machine,
            release=self.env.release,
            system=self.env.system,
            version=self.env.version,
            skills=self.skills,
        )
        self.task_prompt = task


        # TODO(1.4): If any skills are available to the agent, make their
        # descriptions/metadata available to the agent in the prompt.

    def execute_tool_calls(
        self, tool_calls: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        """Execute ``execute`` and ``send_message`` calls in the code sandbox."""

        # TODO(Part 1.3): Parse each call, execute recognized tools, and return
        # one message per call (there may be multiple tool calls in one agent
        # response!). Malformed JSON and unknown tools must become recoverable
        # observations relayed to the agent instead of exceptions.
        resp: list[dict[str, str]] = []
        for tool_call in tool_calls:
            tool_call_id = str(tool_call.get("id", ""))
            tool_call_func = tool_call.get("function", {})
            tool_call_name = tool_call_func.get("name", "")
            tool_call_arguments = tool_call_func.get("arguments")

            if isinstance(tool_call_arguments, str):
                try:
                    tool_call_arguments = json.loads(tool_call_arguments)
                except (json.JSONDecodeError, TypeError):
                    tool_call_arguments = None
            elif isinstance(tool_call_arguments, dict):
                pass
            else:
                tool_call_arguments = None

            if tool_call_arguments is None:
                content = "Error: malformed tool arguments (expected valid JSON)."
            elif tool_call_name == EXECUTE_TOOL["function"]["name"]:
                exec_result = self.env.execute(
                    tool_call_arguments.get("command", ""),
                    timeout=tool_call_arguments.get("timeout"),
                )
                # `output` already holds stdout followed by stderr; sending the
                # separate streams too would repeat the same text to the model.
                content = format_tool_output({
                    key: exec_result[key]
                    for key in ("output", "returncode", "exception_info")
                    if key in exec_result
                })

            elif tool_call_name == SEND_MESSAGE_TOOL["function"]["name"]:
                message = tool_call_arguments.get("summary", "")
                self.submitted_patch = message
                content = "Message sent successfully."
                self.finished = True

            elif tool_call_name == "invoke_skill":
                if self.skills:
                    skill_name = tool_call_arguments.get("name", "")
                    skill = self.skills.get(skill_name)
                    if skill:
                        content = skill["content"]
                    else:
                        content = f"Error: unknown skill '{skill_name}'."
                else:
                    content = "Error: no skills are available to this agent."
            else:
                content = f"Error: unknown tool '{tool_call_name}'."

            resp.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": str(content),
                }
            )

        return resp

