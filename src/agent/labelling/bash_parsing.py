# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Reading an agent's bash command the way bash does, leniently: a quote-aware split into simple
commands at `&&`, `||`, `;`, `|`, `&` and newlines (heredoc bodies and comments skipped, an
unterminated quote running to the end), plus the helpers the labellers share: stripping
environment assignments, `timeout` and `sudo`, spotting setup steps (`cd`, `export`), and
spotting mini-swe-agent's submit.
"""

import re
from dataclasses import dataclass, field


@dataclass
class SimpleCommand:
    """One simple command of a chain or pipe: its words (quotes removed, redirections taken
    out), the redirection operators it uses (`>`, `>>`, `<`, `<<`) and the files its standard
    output is redirected into (`> f`, `>> f`; not `2> f`, `>&2` or `/dev/null`)."""
    words: list = field(default_factory=list)
    redirections: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    piped: bool = False  # reads the previous simple command's output through `|`


_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SEPARATORS = ("&&", "||", ";", "|", "&")


def split_command(command: str) -> list[SimpleCommand]:
    """The simple commands of `command`, in order, empty ones dropped."""
    commands, current = [], SimpleCommand()
    word, quote, heredocs, want_delimiter = None, None, [], False
    target = None  # the redirection whose target the next word is: (operator, file descriptor)
    i, n = 0, len(command)

    def end_word():
        nonlocal word, want_delimiter, target
        if word is not None:
            if want_delimiter:
                heredocs.append(word)
                want_delimiter = False
            elif target is not None:
                operator, fd = target
                if operator in (">", ">>") and fd in ("", "1") and word != "/dev/null":
                    current.outputs.append(word)
                target = None
            else:
                current.words.append(word)
        word = None

    def end_command(piped_next: bool = False):
        nonlocal current, target
        end_word()
        target = None
        if current.words:
            commands.append(current)
        current = SimpleCommand(piped=piped_next)

    while i < n:
        c = command[i]
        if quote is not None:
            if c == quote:
                quote = None
            elif c == "\\" and quote == '"' and i + 1 < n:
                i += 1
                word += command[i]
            else:
                word += c
            i += 1
            continue
        if c in "'\"":
            quote, word = c, word or ""
        elif c == "$" and command.startswith("$'", i):  # ANSI-C quoting
            quote, word = "'", word or ""
            i += 1
        elif c == "$" and command.startswith("$(", i):  # a command substitution is part of its word
            depth, j = 0, i
            while j < n:
                depth += {"(": 1, ")": -1}.get(command[j], 0)
                if depth == 0 and command[j] == ")":
                    break
                j += 1
            word = (word or "") + command[i:j + 1]
            i = j
        elif c in "()" and word is None:  # a subshell: its commands are simple commands of their own
            end_command()
        elif c == "\\" and i + 1 < n:
            if command[i + 1] != "\n":  # a backslash-newline continues the line
                word = (word or "") + command[i + 1]
            i += 1
        elif c == "#" and word is None:  # a comment runs to the end of the line
            while i + 1 < n and command[i + 1] != "\n":
                i += 1
        elif c in " \t":
            end_word()
        elif c == "\n":
            end_command()
            for delimiter in heredocs:  # skip each heredoc's body, up to its delimiter line
                end = command.find("\n", i + 1)
                while end != -1 and command[i + 1:end].strip() != delimiter:
                    i, end = end, command.find("\n", end + 1)
                i = end if end != -1 else n
            heredocs = []
        elif c in "<>":
            fd = ""
            if word is not None and word.isdigit():  # `2>`: the digits name a file descriptor
                fd, word = word, None
            end_word()
            operator = next(op for op in ("<<-", "<<", ">>", ">&", ">", "<") if command.startswith(op, i))
            current.redirections.append(operator.rstrip("-&") or operator)
            want_delimiter = operator.startswith("<<")
            if not want_delimiter:
                target = (operator, fd)
            i += len(operator) - 1
        elif any(command.startswith(sep, i) for sep in _SEPARATORS):
            separator = next(sep for sep in _SEPARATORS if command.startswith(sep, i))
            end_command(piped_next=separator == "|")
            i += len(separator) - 1
        else:
            word = (word or "") + c
        i += 1
    end_command()
    return commands


def strip_wrappers(words: list[str]) -> list[str]:
    """`words` without leading environment assignments and the wrappers `sudo`, `timeout`,
    `env`, `nohup` and `time` (with their options)."""
    words = list(words)
    while words:
        if _ASSIGNMENT.match(words[0]) or words[0] in ("nohup", "time"):
            words.pop(0)
        elif words[0] == "env":
            words.pop(0)
            while words and (words[0].startswith("-") or _ASSIGNMENT.match(words[0])):
                words.pop(0)
        elif words[0] == "sudo":
            words.pop(0)
            while words and words[0].startswith("-"):
                words.pop(0)
        elif words[0] == "timeout":
            words.pop(0)
            while words and words[0].startswith("-"):
                option = words.pop(0)
                if option in ("-s", "-k", "--signal", "--kill-after") and words:
                    words.pop(0)
            if words:
                words.pop(0)  # the duration
        else:
            break
    return words


def program(words: list[str]) -> str:
    return words[0].rsplit("/", 1)[-1] if words else ""


def is_setup(words: list[str]) -> bool:
    """A `cd`, or an `export` that only sets variables: it prepares the command, it is not the
    action. (A bare `FOO=1` is stripped to nothing by `strip_wrappers` already.)"""
    name = program(words)
    return name == "cd" or (name == "export" and all(_ASSIGNMENT.match(w) for w in words[1:]))


# mini-swe-agent ends an episode when the agent runs `echo` with this marker.
SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def is_submit(command: str) -> bool:
    """Whether `command` submits: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` anywhere in it."""
    return any(words[:1] == ["echo"] and SUBMIT_MARKER in words for words in simple_words(command))


def simple_words(command: str) -> list[list[str]]:
    """The words of each simple command of `command`, wrappers stripped, empty ones dropped."""
    return [words for words in (strip_wrappers(c.words) for c in split_command(command)) if words]
