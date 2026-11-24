# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The rule-based labeller: an Action vocabulary label for each command, decided from its syntax.

1. A command that submits (`is_submit`) is `submit`.
2. The command is split into simple commands (`split_command`), wrappers stripped; setup
   (`cd`, variable-only `export`, `source`) and noise (`true`, `sleep`, `clear`, `echo`/`printf`
   that neither writes a file nor prints a variable) are dropped.
3. Each pipe is one unit, labelled by its first program, except that a `tee` into a file makes
   it `write_file`, a `grep` reading a `view_file` makes it `search_file`, `xargs <command>`
   counts as that command, and a pipe whose first program only feeds input (`echo`, a `cat`
   heredoc) is labelled by the program it feeds.
4. The turn's label is the highest-priority unit label (`vocabulary.PRIORITY`); `other` when
   nothing is left.
"""

import re

from agent.labelling.bash_parsing import SimpleCommand, is_setup, is_submit, program, split_command, strip_wrappers
from agent.labelling.vocabulary import EDIT_LABELS, NO_ACTION, OTHER, SUBMIT, VOCABULARY, highest_priority

_PYTHON = re.compile(r"^python(\d+(\.\d+)?)?$")
# Python code that opens a file for writing (or appending), or writes one via pathlib.
_PYTHON_WRITES = re.compile(r"""open\([^)]*,\s*(mode\s*=\s*)?['"][wa]|\.write_text\(|\.write_bytes\(""")

_NOISE = frozenset({"true", "false", ":", "sleep", "clear", "set", "unset", "exit", "wait", "source", ".", "pushd", "popd"})
_VIEW = frozenset({"cat", "head", "tail", "nl", "less", "more", "bat", "awk", "gawk", "wc", "diff", "cmp", "xxd", "od", "strings"})
_SEARCH = frozenset({"grep", "egrep", "fgrep", "rg", "ag", "ack", "ack-grep"})
_RECURSIVE_SEARCH = frozenset({"rg", "ag", "ack", "ack-grep"})  # search a tree by default
_TESTS = frozenset({"pytest", "py.test", "tox", "nosetests", "nox"})
_SHELLS = frozenset({"bash", "sh", "zsh"})
_PACKAGE_MANAGERS = frozenset({"pip", "pip3", "conda", "mamba", "micromamba", "apt", "apt-get", "yum", "poetry", "uv", "npm"})
_PACKAGE_QUERIES = frozenset({"list", "show", "freeze", "check", "info", "search", "--version", "-V", "config", "env"})
_FILE_OPS = frozenset({"rm", "rmdir", "mv", "cp", "mkdir", "chmod", "chown", "ln", "tar", "unzip", "zip", "gzip", "gunzip"})
_LIST = frozenset({"ls", "tree", "du", "dir"})
_EDITORS = frozenset({"vim", "vi", "nano", "emacs", "gedit", "ed", "nvim"})  # interactive: an attempt to edit
# Programs a typo can run into the next word (`find.`, `ack-grep'x'` -> `ack-grepx`), longest first.
_TYPO_PREFIXES = ("ack-grep", "egrep", "grep", "find", "sed")
_ENV = frozenset({"which", "whereis", "pwd", "env", "printenv", "df", "free", "whoami", "uname", "ps", "nproc", "type",
                  "hostname", "id", "date", "lsb_release", "locale", "ulimit", "command"})
# grep options that take the next word as their value
_GREP_VALUE_OPTIONS = frozenset({"-A", "-B", "-C", "-m", "-e", "-f", "-d", "-D", "--include", "--exclude",
                                 "--exclude-dir", "--context", "--after-context", "--before-context",
                                 "--max-count", "--regexp", "--file", "-g", "--glob", "-t", "--type"})


def _is_noise(words: list[str], cmd: SimpleCommand) -> bool:
    name = program(words)
    if name in ("echo", "printf"):
        return not cmd.outputs and not any("$" in w for w in words[1:])
    return name in _NOISE or is_setup(words)


def _search_label(words: list[str], piped: bool) -> str:
    """`search_dir` or `search_file` for a grep-like command."""
    name = program(words)
    recursive, pattern_given, positional = name == "git", False, []
    args = iter(words[1:])
    for word in args:
        if word.startswith("--"):
            option = word.split("=", 1)[0]
            recursive |= option in ("--recursive", "--dereference-recursive")
            pattern_given |= option in ("--regexp", "--file")
            if "=" not in word and option in _GREP_VALUE_OPTIONS:
                next(args, None)
        elif word.startswith("-") and len(word) > 6 and word[1:].isalpha():
            # `grep -n'memoryview' f` (a missing space) reads as the flag `-n` glued to the pattern
            recursive |= word[1] in "rR"
            positional.append(word[2:])
        elif word.startswith("-") and len(word) > 1:
            recursive |= "r" in word or "R" in word
            pattern_given |= word in ("-e", "-f")
            if word in _GREP_VALUE_OPTIONS:
                next(args, None)
        else:
            positional.append(word)
    paths = positional if pattern_given else positional[1:]
    if not paths:  # rg/ag/ack search the tree they run in; grep reads its input
        return "search_dir" if recursive or name in _RECURSIVE_SEARCH or not piped else "search_file"
    if recursive or len(paths) > 1:
        return "search_dir"
    path = paths[0]
    base = path.rstrip("/").rsplit("/", 1)[-1]
    is_file = not path.endswith("/") and not any(g in path for g in "*?[") and "." in base[1:] and base not in (".", "..")
    return "search_file" if is_file else "search_dir"


def _find_label(words: list[str]) -> str:
    """`find`: what an `-exec`'d command does, else `list_dir` for directories only, else `find_file`."""
    if "-exec" in words or "-execdir" in words:
        start = (words.index("-exec") if "-exec" in words else words.index("-execdir")) + 1
        end = next((i for i in range(start, len(words)) if words[i] in (";", "\\;", "+")), len(words))
        executed = [w for w in words[start:end] if w != "{}"]
        if executed:
            label = _search_label(executed + ["."], piped=False) if program(executed) in _SEARCH else command_label(executed)
            return highest_priority([label, "find_file"])
    names = any(w in ("-name", "-iname", "-path", "-ipath", "-regex", "-iregex", "-wholename") for w in words)
    directories_only = any(words[i:i + 2] == ["-type", "d"] for i in range(len(words)))
    return "list_dir" if directories_only and not names else "find_file"


def _python_label(words: list[str], raw: str, cmd: SimpleCommand) -> str:
    args = words[1:]
    if args[:1] in (["--version"], ["-V"]):
        return "inspect_env"
    if args[:1] == ["-m"] and len(args) > 1:
        module = args[1]
        if module in ("pytest", "unittest", "tox", "nose"):
            return "run_tests"
        if module in ("pip", "venv", "virtualenv", "ensurepip"):
            return "inspect_env" if module == "pip" and args[2:3] and args[2] in _PACKAGE_QUERIES else "install"
    script = next((a for a in args if not a.startswith("-")), "")
    if script.rsplit("/", 1)[-1] in ("runtests.py", "run_tests.py"):
        return "run_tests"
    if script.endswith("setup.py") and any(a in ("install", "develop", "build_ext", "egg_info") for a in args):
        return "install"
    inline = "-c" in args or "<<" in cmd.redirections or script in ("", "-")
    if inline and _PYTHON_WRITES.search(raw):
        return "edit_file"
    return "run_python"


def _known(name: str) -> bool:
    return name in _KNOWN or _PYTHON.match(name) is not None or name.endswith((".py", ".sh"))


def command_label(words: list[str], raw: str = "", cmd: SimpleCommand = None) -> str:
    """The vocabulary label of one simple command (wrappers already stripped), on its own."""
    cmd = cmd or SimpleCommand(words=words)
    name, args = program(words), words[1:]
    if not _known(name):
        typo = next((prefix for prefix in _TYPO_PREFIXES if name.startswith(prefix)), None)
        if typo is not None:  # `grep'x' f` reads as `grep x f`: the glued word is the next argument
            rest = name[len(typo):]
            words = [typo, *([rest] if rest else []), *args]
            name, args = typo, words[1:]
    if name in ("cat", "echo", "printf") and cmd.outputs:
        return "write_file"
    if name == "touch":
        return "write_file"
    if name in ("echo", "printf"):
        return "inspect_env"  # not noise, so it prints a variable
    if name == "sed":
        return "edit_file" if any(a == "--in-place" or (a.startswith("-i") and not a.startswith("--")) for a in args) else "view_file"
    if name == "perl":
        return "edit_file" if any(a.startswith("-") and "i" in a for a in args) else "run_script"
    if name == "awk" or name == "gawk":
        return "edit_file" if "inplace" in args else "view_file"
    if name == "patch":
        return "edit_file"
    if name == "git":
        sub = next((a for a in args if not a.startswith("-")), "")
        if sub in ("apply", "am"):
            return "edit_file"
        if sub == "grep":
            return _search_label(words[:1] + args[args.index("grep") + 1:], piped=False)
        return "git"
    if name in _SEARCH:
        return _search_label(words, cmd.piped)
    if name.startswith("find") or name == "locate":  # `find.` and the like are typos of `find .`
        return _find_label(words) if name.startswith("find") else "find_file"
    if name in _TESTS:
        return "run_tests"
    if _PYTHON.match(name) or name.endswith(".py"):
        return _python_label(words if _PYTHON.match(name) else ["python", *words], raw, cmd)
    if name in _SHELLS:
        if "-c" in args and args.index("-c") + 1 < len(args):
            return label_command(args[args.index("-c") + 1])
        return "run_script"
    if name.endswith(".sh") or name == "make" or words[0].startswith(("./", "/")):
        return "run_script"
    if name in _PACKAGE_MANAGERS:
        sub = next((a for a in args if not a.startswith("-") or a in ("--version", "-V")), "")
        return "inspect_env" if sub in _PACKAGE_QUERIES else "install"
    if name in ("virtualenv", "pipenv"):
        return "install"
    if name in _EDITORS:
        return "edit_file"
    if name in _FILE_OPS:
        return "file_ops"
    if name in _LIST:
        return "list_dir"
    if name in _ENV:
        return "inspect_env"
    if name in _VIEW:
        return "view_file"
    return OTHER


_KNOWN = (_NOISE | _VIEW | _SEARCH | _TESTS | _SHELLS | _PACKAGE_MANAGERS | _FILE_OPS | _LIST | _ENV | _EDITORS
          | {"cat", "echo", "printf", "touch", "sed", "perl", "patch", "git", "find", "locate", "make", "tee", "xargs",
             "virtualenv", "pipenv", "cd", "export"})


def _pipe_label(unit: list[tuple[SimpleCommand, list[str]]], raw: str) -> str:
    """The label of one pipe `A | B | ...` (setup and noise already marked in `unit`)."""
    if any(program(words) == "tee" and cmd.outputs + [w for w in words[1:] if not w.startswith("-") and w != "/dev/null"]
           for cmd, words in unit):
        return "write_file"
    acting = [(cmd, words) for cmd, words in unit if not _is_noise(words, cmd)]
    if not acting:
        return OTHER
    first_cmd, first = acting[0]
    # A program that only feeds input to the next one (`cat <<EOF | python -`) is not the action.
    feeds = program(first) == "cat" and "<<" in first_cmd.redirections and not first[1:] and not first_cmd.outputs
    if feeds and len(acting) > 1:
        acting = acting[1:]
        first_cmd, first = acting[0]
    label = command_label(first, raw, first_cmd)
    for cmd, words in acting[1:]:
        name = program(words)
        if name == "xargs":
            rest = list(words[1:])
            while rest and rest[0].startswith("-"):
                option = rest.pop(0)
                if option in ("-I", "-n", "-P", "-d", "-L", "-s", "-E") and rest:
                    rest.pop(0)
            if rest:
                inner = "search_dir" if program(rest) in _SEARCH else command_label(rest, raw)
                label = highest_priority([label, inner])
        elif name in _SEARCH and label == "view_file":
            label = "search_file"
    return label


def label_command(command: str) -> str:
    """The vocabulary label of one turn's command."""
    if not command.strip():
        return NO_ACTION
    if is_submit(command):
        return SUBMIT
    units, current = [], []
    for cmd in split_command(command):
        words = strip_wrappers(cmd.words)
        if not words:
            continue
        if not cmd.piped and current:
            units.append(current)
            current = []
        if is_setup(words) and not cmd.piped:
            continue
        current.append((cmd, words))
    if current:
        units.append(current)
    return highest_priority(_pipe_label(unit, command) for unit in units)


class RuleBasedLabeller:
    """Labels each command with `label_command`: deterministic, free, no model."""

    name = "rule_based"
    edit_labels = EDIT_LABELS
    vocabulary = frozenset(VOCABULARY)

    def labels(self, commands: list[str]) -> list[str]:
        return [label_command(command) for command in commands]
