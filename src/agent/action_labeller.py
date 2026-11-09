# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Action labellers for the trajectory analysis: a labeller maps a turn's command to an Action
label, has a name (its output subfolder) and declares which of its labels are edits.

The rule-based labeller reads the command as bash does, leniently: a quote-aware split into
simple commands at `&&`, `||`, `;`, `|`, `&` and newlines (heredoc bodies and comments skipped,
an unterminated quote running to the end), then labels the first simple command that is not a
`cd`, after stripping environment assignments, `timeout` and `sudo`.
"""

import re
from dataclasses import dataclass, field
from typing import Protocol


class Labeller(Protocol):
    name: str
    edit_labels: frozenset

    def label(self, command: str) -> str: ...


@dataclass
class SimpleCommand:
    """One simple command of a chain or pipe: its words (quotes removed) and the redirection
    operators it uses (`>`, `>>`, `<`, `<<`)."""
    words: list = field(default_factory=list)
    redirections: list = field(default_factory=list)
    piped: bool = False  # reads the previous simple command's output through `|`


_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SEPARATORS = ("&&", "||", ";", "|", "&")


def split_command(command: str) -> list[SimpleCommand]:
    """The simple commands of `command`, in order, empty ones dropped."""
    commands, current = [], SimpleCommand()
    word, quote, heredocs, want_delimiter = None, None, [], False
    i, n = 0, len(command)

    def end_word():
        nonlocal word, want_delimiter
        if word is not None:
            if want_delimiter:
                heredocs.append(word)
                want_delimiter = False
            else:
                current.words.append(word)
        word = None

    def end_command(piped_next: bool = False):
        nonlocal current
        end_word()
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
            end_word()
            operator = next(op for op in ("<<-", "<<", ">>", ">&", ">", "<") if command.startswith(op, i))
            current.redirections.append(operator.rstrip("-&") or operator)
            want_delimiter = operator.startswith("<<")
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


def _strip_wrappers(words: list[str]) -> list[str]:
    """`words` without leading environment assignments, `sudo` and `timeout` (and their options)."""
    words = list(words)
    while words:
        if _ASSIGNMENT.match(words[0]):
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


def _program(words: list[str]) -> str:
    return words[0].rsplit("/", 1)[-1] if words else ""


def _is_setup(words: list[str]) -> bool:
    """A `cd`, or an `export` that only sets variables: it prepares the command, it is not the
    action. (A bare `FOO=1` is stripped to nothing by `_strip_wrappers` already.)"""
    program = _program(words)
    return program == "cd" or (program == "export" and all(_ASSIGNMENT.match(w) for w in words[1:]))


SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
_PYTHON = re.compile(r"^python(\d+(\.\d+)?)?$")
_SHELLS = frozenset({"bash", "sh", "zsh"})


class RuleBasedLabeller:
    """Labels a command by the program its first simple command runs, `cd`s and variable-only
    `export`s skipped (a command that is nothing else is labelled by its first), with
    overrides for the actions B.3 cares about:

      * `submit`: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` anywhere in the command;
      * `sed_edit`: `sed -i` / `--in-place`;
      * `write_file`: `cat`, `echo` or `printf` redirected into a file (heredocs included), or
        `tee` in the same pipe;
      * `pytest`: `pytest` / `python -m pytest`;
      * `python`: any other `python`, `python3`, `python3.x` or `*.py` run;
      * `bash`: a `bash` / `sh` / `zsh` or `*.sh` run, so each script is not a label of its own.
    """

    name = "rule_based"
    # `patch` applies a diff in place: an edit, though it has no override of its own.
    edit_labels = frozenset({"sed_edit", "write_file", "patch"})

    def label(self, command: str) -> str:
        simple = [(c, _strip_wrappers(c.words)) for c in split_command(command)]
        simple = [(c, words) for c, words in simple if words]
        if any(words[0] == "echo" and SUBMIT_MARKER in words for _, words in simple):
            return "submit"
        acting = [i for i, (_, words) in enumerate(simple) if not _is_setup(words)]
        if not acting:
            return _program(simple[0][1]) if simple else ""
        first = acting[0]
        head, words = simple[first]
        program = _program(words)
        pipe = []  # the programs reading `head`'s output through `|`
        for following, following_words in simple[first + 1:]:
            if not following.piped:
                break
            pipe.append(_program(following_words))
        if program == "sed" and any(w == "--in-place" or (w.startswith("-i") and not w.startswith("--")) for w in words[1:]):
            return "sed_edit"
        if (program in ("cat", "echo", "printf") and {">", ">>"} & set(head.redirections)) or "tee" in [program, *pipe]:
            return "write_file"
        if program == "pytest" or (_PYTHON.match(program) and words[1:3] == ["-m", "pytest"]):
            return "pytest"
        if _PYTHON.match(program) or program.endswith(".py"):
            return "python"
        if program in _SHELLS or program.endswith(".sh"):
            return "bash"
        return program


# The labellers the CLI can name; each writes to a subfolder named after it.
LABELLERS = {RuleBasedLabeller.name: RuleBasedLabeller}
