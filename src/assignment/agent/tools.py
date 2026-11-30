"""Tool definitions exposed to the model, in the OpenAI tool-calling format."""

EXECUTE_TOOL = {
    "type": "function",
    "function": {
        "name": "execute",
        "description": (
            "Run a bash command and return its stdout, stderr, and exit code. "
            "A non-zero exit code is reported, not raised.\n"
            "\n"
            "Every command runs in a new subshell, so a `cd` or an export does not "
            "carry over to the next command. Use the `cwd` and `env` arguments "
            "instead. Files you write do persist.\n"
            "\n"
            "Commands are non-interactive and cannot prompt for input, so pass "
            "flags like `-y` where a command would otherwise ask for confirmation. "
            "Prefer commands that produce little output; when reading a file, use "
            "`head`, `tail`, or `sed -n '10,20p'` rather than printing all of it.\n"
            "\n"
            "Useful patterns:\n"
            "- Create a file: `cat <<'EOF' > newfile.py` ... `EOF`\n"
            "- Edit in place: `sed -i 's/old/new/g' filename.py` (drop the trailing "
            "`g` to replace only the first match; restrict to a line range with "
            "`sed -i '1,10s/old/new/g'`)\n"
            "- View numbered lines: `nl -ba filename.py | sed -n '10,20p'`"
        ),
        # The nested env object intentionally accepts arbitrary variable names,
        # which is incompatible with strict schemas on some providers.
        "strict": False,
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "anyOf": [
                        {
                            "type": "string",
                            "description": 'A shell command line, e.g. "ls -la | head".',
                        },
                        {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                'The command as an argv list, e.g. ["ls", "-la"]. '
                                "Use this with shell=false when arguments contain "
                                "characters the shell would interpret."
                            ),
                        },
                    ],
                    "description": "The command to run.",
                },
                "shell": {
                    "type": ["boolean", "null"],
                    "description": (
                        "Whether to run the command through a shell, which enables "
                        "pipes, redirection, and globbing. Defaults to true. Set to "
                        "false when passing an argv list."
                    ),
                },
                "cwd": {
                    "type": ["string", "null"],
                    "description": (
                        "Absolute path to run the command in. Defaults to the "
                        "sandbox's current working directory."
                    ),
                },
                "timeout": {
                    "type": ["number", "null"],
                    "description": (
                        "Seconds to allow the command to run before killing it. "
                        "Defaults to no timeout."
                    ),
                },
                "env": {
                    "type": ["object", "null"],
                    "additionalProperties": {"type": "string"},
                    "description": "Extra environment variables to set for this command.",
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
}

SEND_MESSAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "send_message",
        "description": ("Send a message to the user."),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": ("Content of the message"),
                },
            },
            "required": ["summary"],
            "additionalProperties": False,
        },
    },
}

INVOKE_SKILL_TOOL = {
    "type": "function",
    "function": {
        "name": "invoke_skill",
        "description": (
            "Load a skill and return its instructions. A skill is a short guide "
            "for one kind of work, written ahead of time.\n"
            "\n"
            "Call this before starting work a skill covers, and follow what it "
            "says in place of your default approach."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": (
                        "The skill's directory name, for example `hello-skill`."
                    ),
                },
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
}

# TODO(3.1.a): Define an OpenAI function-tool schema named ``play_move``.
# It must accept exactly one required string argument named ``move``, explain
# that moves use UCI notation (for example e2e4), and reject extra arguments.
PLAY_MOVE_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "play_move",
        "description": (
            "Play one move as White in the live chess game and return the new "
            "state, including Black's reply and the next legal moves.\n"
            "\n"
            "The move changes the real game and cannot be undone, so play "
            "exactly one move per call and pick it from the current "
            "`legal_moves`. An illegal or malformed move is reported back as "
            "an error and the position is left unchanged."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "move": {
                    "type": "string",
                    "description": (
                        "The move in UCI notation: the from-square followed by "
                        "the to-square, e.g. `e2e4` or `g1f3`. Add the promotion "
                        "piece in lowercase when a pawn promotes, e.g. `e7e8q`. "
                        "Castling is written as the king's move, e.g. `e1g1`. "
                        "Do not use SAN such as `Nf3` or `O-O`."
                    ),
                },
            },
            "required": ["move"],
            "additionalProperties": False,
        },
    },
}

# TODO(3.3): Define the `simulate_move` tool, like the `play_move` tool.
SIMULATE_MOVE_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "simulate_move",
        "description": (
            "Inspect a chess position, or preview the result of one move, "
            "WITHOUT changing the live game.\n"
            "\n"
            "Pass only `fen` (and `move: null`) to get that position's turn, "
            "pieces, legal moves and terminal status. Pass `fen` plus a UCI "
            "`move` to get the position after exactly that one ply; the move "
            "may be for either side, whichever is to move in the FEN. Chain "
            "calls by feeding the returned `fen` back in to look further ahead. "
            "Nothing is played: use `play_move` to actually move. Repetition "
            "draws cannot be detected because a FEN has no move history."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "fen": {
                    "type": "string",
                    "description": (
                        "A complete FEN with all six fields, e.g. "
                        "`rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1`. "
                        "Copy it from a chess state or a previous simulate_move result."
                    ),
                },
                "move": {
                    "type": ["string", "null"],
                    "description": (
                        "The move to simulate in UCI notation, e.g. `e2e4`, or "
                        "`e7e8q` for a promotion. Use null to only inspect the "
                        "position. Do not use SAN such as `Nf3`."
                    ),
                },
            },
            "required": ["fen", "move"],
            "additionalProperties": False,
        },
    },
}

# TODO(3.4): Define the `run_python` tool. The model passes one Python
# snippet that can call simulate_move and play_move as plain functions.
RUN_PYTHON_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "run_python",
        "description": (
            "Run a Python snippet in a sandbox next to the chess server, to "
            "search for a move with code instead of one tool call at a time.\n"
            "\n"
            "Two functions are predefined and can be called directly:\n"
            "- `simulate_move(fen, move=None) -> dict`: inspect a position, or "
            "preview one ply, without changing the live game. Returns `fen`, "
            "`squares`, `turn`, `legal_moves`, `in_check`, and terminal fields "
            "such as `game_over`, `winner` and `result`.\n"
            "- `play_move(move) -> dict`: play one White move in the live game "
            "and return the new state after Black replies. This cannot be "
            "undone: call it at most once per snippet, after the search.\n"
            "A failed call (bad FEN, illegal move) raises RuntimeError at that "
            "line.\n"
            "\n"
            "Only printed output comes back: `print` what you need. The result "
            "is JSON with `stdout`, `stderr` and `error` (the exception, if the "
            "snippet raised). Each call starts a fresh process, so variables do "
            "not carry over between calls; copy the current FEN into the code. "
            "A snippet that runs longer than about three minutes is stopped."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": (
                        "Complete Python source to execute, e.g. "
                        "`s = simulate_move(fen)` followed by a search over "
                        "`s['legal_moves']` and a final `play_move(best)`. "
                        "Do not redefine simulate_move or play_move."
                    ),
                },
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    },
}
