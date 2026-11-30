"""Chess tool implementations, decoupled from the agent that registers them.

Every function here takes the HTTP client explicitly instead of reading it off
an agent, so the same code can run in the agent process or inside the sandbox
beside the server it talks to.
"""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx

CHESS_PORT = 8000
# run_python 单次执行的最长时间；超时会变成 <chess_error>
RUN_PYTHON_TIMEOUT_SECONDS = 180


def _request_state(
    client: httpx.Client, method: str, endpoint: str, **kwargs: Any
) -> dict[str, Any]:
    """Make one chess API request and validate its JSON response."""

    response = client.request(method, endpoint, **kwargs)
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError(
            f"Chess server returned non-JSON ({response.status_code})."
        ) from exc
    if response.status_code >= 400:
        detail = (
            payload.get("detail", payload) if isinstance(payload, dict) else payload
        )
        raise ValueError(str(detail))
    if not isinstance(payload, dict):
        raise RuntimeError("Chess server response must be a JSON object.")
    return payload


def _simulate_move(client: httpx.Client, arguments: str) -> str:
    """New tool: inspect FEN or simulate one ply without changing the game.

    Takes the raw JSON arguments of one tool call and returns the observation
    to send back, so a bad argument or a server error reaches the model as a
    recoverable ``<chess_error>`` instead of ending the run.
    """
    # TODO(Part 3.3.b): Parse the arguments, call the provided
    # /api/simulate endpoint with fen and optional move, and return its JSON.
    # Catch any errors raised by the tool and return an error message between
    # `<chess_error></chess_error>` for the agent to address. Cover malformed
    # JSON arguments, arguments that are not an object, a missing or
    # non-string fen, a non-string move, a position or move the server rejects,
    # and a transport failure.

    try:
        args = json.loads(arguments)
    except (json.JSONDecodeError, TypeError) as exc:
        return (
            f"<chess_error>Arguments must be valid JSON: {exc}. "
            'Expected e.g. {"fen": "<FEN>", "move": "e2e4"}.</chess_error>'
        )
    if not isinstance(args, dict):
        return (
            "<chess_error>Arguments must be a JSON object, e.g. "
            '{"fen": "<FEN>", "move": "e2e4"}.</chess_error>'
        )

    # fen 必填，且必须是非空字符串
    fen = args.get("fen")
    if not isinstance(fen, str) or not fen.strip():
        return (
            "<chess_error>`fen` is required and must be a non-empty FEN string "
            "with all six fields.</chess_error>"
        )

    # move 可选：不传或传 null 表示只查看局面；传了就必须是非空字符串
    move = args.get("move")
    if move is not None and (not isinstance(move, str) or not move.strip()):
        return (
            "<chess_error>`move` must be a non-empty UCI string such as e2e4 "
            "(or e7e8q for promotion). Omit it, or pass null, to only inspect "
            "the position.</chess_error>"
        )

    payload: dict[str, Any] = {"fen": fen.strip()}
    if move is not None:
        payload["move"] = move.strip()

    try:
        state = _request_state(client, "POST", "/api/simulate", json=payload)
    except ValueError as exc:  # 服务器拒绝（4xx）：FEN 不合法，或这步棋不合法
        if move is None:
            return f"<chess_error>Position rejected: {exc}</chess_error>"
        return (
            f"<chess_error>Simulating {move!r} was rejected: {exc} "
            "Check the position's legal_moves before choosing a move.</chess_error>"
        )
    except (httpx.HTTPError, RuntimeError) as exc:  # 网络错误 / 响应不是 JSON
        return f"<chess_error>Chess server request failed: {exc}</chess_error>"
    return json.dumps(state)


def _play_move(client: httpx.Client, arguments: str) -> str:
    """Existing tool: play one move as White and return the resulting state.

    Takes the raw JSON arguments of one tool call. Returns the new state, or a
    `<chess_error>` observation if the move could not be played.
    """
    # TODO(3.1.b): Parse the arguments and POST {"move": <uci move>} to
    # /api/move. Return its JSON object. Catch any errors raised by the
    # tool and return an error message between `<chess_error></chess_error>`
    # for the agent to address. Cover malformed JSON arguments, arguments
    # that are not an object, a missing or non-string fen, a non-string move,
    # a position or move the server rejects, and a transport failure.
    try:
        args = json.loads(arguments)
    except (json.JSONDecodeError, TypeError) as exc:
        return f"<chess_error>Arguments must be valid JSON: {exc}</chess_error>"
    if not isinstance(args, dict):
        return '<chess_error>Arguments must be a JSON object like {"move": "e2e4"}.</chess_error>'
    move = args.get("move")
    if not isinstance(move, str) or not move.strip():
        return "<chess_error>`move` must be a non-empty UCI string, e.g. e2e4.</chess_error>"

    try:
        state = _request_state(client, "POST", "/api/move", json={"move": move.strip()})
    except ValueError as exc:                       # 服务器拒绝了这步棋（4xx）
        return f"<chess_error>Move {move!r} was rejected: {exc}</chess_error>"
    except (httpx.HTTPError, RuntimeError) as exc:  # 网络错误 / 响应不是 JSON
        return f"<chess_error>Chess server request failed: {exc}</chess_error>"
    return json.dumps(state)


def _run_python(env: Any, port: int, arguments: str) -> str:
    """New tool: run Python with access to the existing registered tools.

    The snippet runs inside the sandbox, which already has the tool
    implementations and the chess server, so code the model wrote never
    executes in the agent process.
    """
    # TODO(3.4): parse the arguments and run the code in the
    # sandbox with the registered tools available by name.
    #
    # `/opt/assignment/sandbox_python.py` is a script on the `env` sandbox
    # that has access to the same tool definitions in this file. Use it to run
    # the code that the model produced as an argument to the run_python tool.
    # The script accepts two positional arguments -- `port` and a base64-encoded
    # string of code (to prevent issues with quoting). Implement this tool
    # call.
    #
    # The script prints one JSON object with `stdout`, `stderr`, and `error`
    # from running the code -- return that string as it is.
    #
    # A non-zero returncode means the sandbox itself failed, not the model's
    # code. Report `exception_info` or `stderr` as a <chess_error>.
    #
    # Return <chess_error>{message}</chess_error> if there are issues like type
    # mismatches or parsing failures.

    # 1. 解析参数：必须是 JSON 对象，且 code 是非空字符串
    try:
        args = json.loads(arguments)
    except (json.JSONDecodeError, TypeError) as exc:
        return (
            f"<chess_error>Arguments must be valid JSON: {exc}. "
            'Expected e.g. {"code": "print(simulate_move(fen))"}.</chess_error>'
        )
    if not isinstance(args, dict):
        return (
            "<chess_error>Arguments must be a JSON object, e.g. "
            '{"code": "print(simulate_move(fen))"}.</chess_error>'
        )
    code = args.get("code")
    if not isinstance(code, str) or not code.strip():
        return "<chess_error>`code` must be a non-empty string of Python source.</chess_error>"

    # 2. 代码转成 base64：只含 A-Z a-z 0-9 + / =，放进 shell 命令不会有引号问题
    encoded = base64.b64encode(code.encode("utf-8")).decode("ascii")
    command = f"python /opt/assignment/sandbox_python.py {int(port)} {encoded}"

    # 3. 在 sandbox 里运行
    result = env.execute(command, timeout=RUN_PYTHON_TIMEOUT_SECONDS)

    # 4. 返回码非 0 = sandbox 本身出错（超时、脚本崩了），不是模型代码的异常；
    #    模型代码抛的异常会被脚本捕获，放进 JSON 的 error 字段，返回码仍是 0
    if result.get("returncode") != 0:
        detail = (
            result.get("exception_info")
            or (result.get("stderr") or "").strip()
            or f"exit code {result.get('returncode')}"
        )
        return f"<chess_error>The Python sandbox failed: {detail}</chess_error>"

    output = result.get("stdout") or ""
    if not output.strip():
        return "<chess_error>The Python sandbox returned no result.</chess_error>"
    # 5. 原样返回脚本打印的 JSON：{"stdout": ..., "stderr": ..., "error": ...}
    return output


def _invoke_skill(skills: dict[str, dict[str, str]], arguments: str) -> str:
    """Existing tool: load one skill's instructions into the conversation."""
    # TODO(3.5): parse the arguments and return the named skill's content.
    # Return <chess_error>{message}</chess_error> if there are issues like type
    # mismatches or parsing failures.
    available = ", ".join(sorted(skills)) or "(none)"

    # 1. 解析参数：必须是 JSON 对象
    try:
        args = json.loads(arguments)
    except (json.JSONDecodeError, TypeError) as exc:
        return (
            f"<chess_error>Arguments must be valid JSON: {exc}. "
            'Expected e.g. {"name": "select-move"}.</chess_error>'
        )
    if not isinstance(args, dict):
        return (
            "<chess_error>Arguments must be a JSON object, e.g. "
            '{"name": "select-move"}.</chess_error>'
        )

    # 2. name 必须是非空字符串
    name = args.get("name")
    if not isinstance(name, str) or not name:
        return (
            "<chess_error>`name` must be a non-empty string naming a skill. "
            f"Available skills: {available}.</chess_error>"
        )

    # 3. 查找 skill，找不到时列出可用的名字，方便模型改正
    if not skills:
        return "<chess_error>No skills are available to this agent.</chess_error>"
    skill = skills.get(name)
    if skill is None:
        return (
            f"<chess_error>Unknown skill {name!r}. "
            f"Available skills: {available}.</chess_error>"
        )

    # 4. 成功：返回完整的 skill 内容
    return skill["content"]


def _game_state(client: httpx.Client, reset: bool = False) -> dict:
    """Read the live game, or start a new one and read the opening position."""

    method, endpoint = ("POST", "/api/reset") if reset else ("GET", "/api/state")
    return _request_state(client, method, endpoint)
