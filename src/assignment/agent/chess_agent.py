"""The Part 3 chess agent: reuse the shared loop with one new domain tool."""

from __future__ import annotations

import json
from typing import Any, Callable

import httpx

from assignment.agent.base import (
    DEFAULT_COMPACTION_KEEP_RECENT_STEPS,
    DEFAULT_COMPACTION_MAX_TOKENS,
    Agent,
)
from assignment.agent.chess_tools import (
    _game_state,
    _invoke_skill,
    _play_move,
    CHESS_PORT,
    _run_python,
    _simulate_move,
)
from assignment.agent.tools import (
    INVOKE_SKILL_TOOL,
    PLAY_MOVE_TOOL,
    RUN_PYTHON_TOOL,
    SIMULATE_MOVE_TOOL,
)
from assignment.prompts import (
    CHESS_AGENT_NO_LEGAL_MOVES_PROMPT_TEMPLATE,
    CHESS_AGENT_SYSTEM_PROMPT_TEMPLATE,
    PROGRAMMATIC_CHESS_PROMPT,
)
from assignment.env import Environment


def format_chess_state(
    state: dict[str, Any], *, include_legal_moves: bool = True
) -> str:
    """Turn chess API JSON into a compact observation an LLM can act on."""

    squares = state.get("squares", {})
    board_lines = ["    a b c d e f g h"]
    for rank in range(8, 0, -1):
        pieces = [squares.get(f"{file}{rank}", ".") for file in "abcdefgh"]
        board_lines.append(f"{rank} | {' '.join(pieces)} | {rank}")
    board_lines.append("    a b c d e f g h")

    recent_history = state.get("history", [])[-8:]
    history = (
        " ".join(
            f"{item.get('ply', '?')}:{item.get('san', '?')}" for item in recent_history
        )
        or "(none)"
    )
    legal_moves = " ".join(state.get("legal_moves", [])) or "(none)"
    board_text = "\n".join(board_lines)

    observation = (
        "<chess_state>\n"
        f"status: {state.get('status', 'unknown')}\n"
        f"turn: {state.get('turn', 'unknown')}\n"
        f"in_check: {state.get('in_check', False)}\n"
        f"game_over: {state.get('game_over', False)}\n"
        f"fen: {state.get('fen', '')}\n"
        f"human_move: {state.get('human_move') or '(none)'}\n"
        f"engine_move: {state.get('engine_move') or '(none)'}\n"
        "board:\n"
        f"{board_text}\n"
        f"recent_history: {history}\n"
    )
    if include_legal_moves:
        observation += f"legal_moves: {legal_moves}\n"
    return observation + "</chess_state>"


class ChessAgent(Agent):
    """An agent that plays White against the server's deterministic Black bot."""

    def __init__(
        self,
        environment: Environment,
        model: str | None = None,
        logs_save_path: str | None = None,
        step_limit: int = 200,
        skills_path: str | None = None,
        auto_stop_environment: bool = True,
        http_client: Any | None = None,
        reset_game: bool = True,
        compact_threshold_tokens: int | None = None,
        compaction_keep_recent_steps: int = None,
        compaction_max_tokens: int = None,
        programmatic_tools: bool = False,
        python_sandbox_port: int = CHESS_PORT,
        include_legal_moves: bool = True,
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

        # TODO(Part 3): Register the play_move tool schema from tools.py.
        self.tools.append(PLAY_MOVE_TOOL)
        self.tools.append(SIMULATE_MOVE_TOOL)
        if programmatic_tools:
            self.tools.append(RUN_PYTHON_TOOL)

        # run_python always executes in the sandbox, on the port the chess
        # server is listening on there.
        self.python_sandbox_port = python_sandbox_port
        self.include_legal_moves = include_legal_moves

        if http_client is None:
            server_url = getattr(environment, "server_url", "")
            if not server_url:
                raise ValueError(
                    "ChessAgent needs an environment with server_url or an http_client."
                )
            http_client = httpx.Client(base_url=server_url, timeout=20)
        self.chess_client = http_client

        initial_state = _game_state(self.chess_client, reset=reset_game)
        self.last_state = initial_state
        self.finished = bool(initial_state.get("game_over"))
        prompt_template = (
            CHESS_AGENT_SYSTEM_PROMPT_TEMPLATE
            if include_legal_moves
            else CHESS_AGENT_NO_LEGAL_MOVES_PROMPT_TEMPLATE
        )
        self.system_prompt = prompt_template.render()
        if programmatic_tools:
            self.system_prompt += "\n\n" + PROGRAMMATIC_CHESS_PROMPT
        if self.skills:
            catalog = "\n".join(skill["metadata"] for skill in self.skills.values())
            self.system_prompt += (
                "\n\nReusable skills are available. Call `invoke_skill` with a "
                "skill's name to load its instructions, and follow them in place "
                f"of your default approach.\n\n<skills>\n{catalog}\n</skills>\n"
            )
        opening_instruction = (
            "Choose one move from legal_moves and call play_move."
            if include_legal_moves
            else "Infer a legal move from the board and FEN, then call play_move."
        )
        self.task_prompt = (
            f"Play this game as White. {opening_instruction}\n\n"
            f"{self.format_state(initial_state)}"
        )

        # 标记本轮是否移动
        self._moved_this_turn = False

        # 工具名 -> 处理函数
        self._tool_handlers: dict[str, Callable[[str], str]] = {
            "play_move": self._handle_play_move,
            "simulate_move": self._handle_simulate_move,
            "run_python":    self._handle_run_python,
            "invoke_skill":  self._handle_invoke_skill,
        }

    def format_state(self, state: dict[str, Any]) -> str:
        """Format a state according to this run's observation condition."""

        return format_chess_state(state, include_legal_moves=self.include_legal_moves)

    def execute_tool_calls(
        self, tool_calls: list[dict[str, Any]]
    ) -> list[dict[str, str]]:
        """Execute model-generated ``play_move`` calls against the chess API."""

        # TODO(Part 3.1):
        # 1. Dispatch on the function name, and ignore a tool this agent did
        #    not register.
        # 2. Hand the raw arguments to the matching chess_tools helper, with
        #    self.chess_client as its first argument. Each helper takes the
        #    client explicitly so the same code can run inside the sandbox.
        # 3. Format a played move with self.format_state, then update
        #    last_state and finished.
        # 4. Link every observation to its call with tool_call_id.
        # 5. Turn malformed, unknown, rejected, or extra parallel calls into
        #    recoverable <chess_error> observations instead of crashing.
        resp: list[dict[str, str]] = []
        registered = {tool["function"]["name"] for tool in self.tools}
        self._moved_this_turn = False

        for tool_call in tool_calls:
            tool_call_id = str(tool_call.get("id", ""))
            tool_call_func = tool_call.get("function", {})
            tool_call_name = tool_call_func.get("name", "")
            tool_call_arguments = tool_call_func.get("arguments") or ""

            if isinstance(tool_call_arguments, str):
                pass
            elif isinstance(tool_call_arguments, dict):
                tool_call_arguments = json.dumps(tool_call_arguments)
            else:
                tool_call_arguments = None

            content = ""
            if tool_call_arguments is None:
                content = "<chess_error>Error: malformed tool arguments (expected valid JSON).</chess_error>"
            else:
                handler = self._tool_handlers.get(tool_call_name)
                
                if tool_call_name not in registered or handler is None:
                    available = ", ".join(sorted(registered))
                    content = f"<chess_error>Unknown tool {tool_call_name!r}. Available tools: {available}.</chess_error>"
                else:
                    try:
                        content = handler(tool_call_arguments)
                    except Exception as exc:       # 兜底：handler 出现意外也不能让整个 run 崩掉
                        content = f"<chess_error>{tool_call_name} failed unexpectedly: {exc}</chess_error>"

            resp.append({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": str(content),
            })


        # TODO(Part 3.3-4): add cases for simulate_move and run_python, with
        # linked observations and recoverable errors, just like the old tool.
        return resp

    def _handle_play_move(self, move: str) -> str:
        """handle the play_move tool call, update last_state and finished, and return the observation."""

        if self.finished:
            return "<chess_error>Error: game is already over; no more moves can be played.</chess_error>"

        if self._moved_this_turn:
            return ("<chess_error>Only one move can be played per turn, so this call was "
                    "skipped. Read the new position and call play_move again.</chess_error>")

        result = _play_move(self.chess_client, move)
        if result.startswith("<chess_error>"):
            return result

        state = json.loads(result)
        self._moved_this_turn = True
        self.last_state = state
        self.finished = bool(state.get("game_over"))
        return self.format_state(state)

    def _handle_simulate_move(self, arguments: str) -> str:
        """handle the simulate_move tool call and return the observation.

        Simulation is stateless: it never touches last_state, finished or
        _moved_this_turn, so the model can call it any number of times in one
        turn (and even after the game is over) before or after play_move.
        """

        # 成功时原样返回 JSON（作业要求，run_python 里的代码也要解析它）；
        # 失败时 _simulate_move 已经包成 <chess_error>
        return _simulate_move(self.chess_client, arguments)

    def _handle_run_python(self, arguments: str) -> str:
        raw_result = _run_python(self.env, self.python_sandbox_port, arguments)

        # update latest state
        try:
            self.last_state = _game_state(self.chess_client)
            self.finished = bool(self.last_state.get("game_over"))
            state_text = self.format_state(self.last_state)
        except Exception as exc:
            state_text = f"<chess_error>Could not re-read the board after the snippet: {exc}</chess_error>"

        result = (
            "<run_python_result>\n"
            + raw_result
            + "\n</run_python_result>\n"
            + state_text
        )
        return result

    def _handle_invoke_skill(self, arguments: str) -> str:
        """handle the invoke_skill tool call and return the skill's content."""

        # 解析参数、查找 skill、出错时返回 <chess_error>，都在 _invoke_skill 里完成
        return _invoke_skill(self.skills, arguments)
