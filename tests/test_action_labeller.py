# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The rule-based Action labeller of the trajectory analysis: commands in, Action labels out.
"""

import pytest

from agent.action_labeller import RuleBasedLabeller

LABELLER = RuleBasedLabeller()


@pytest.mark.parametrize("command, label", [
    ("ls -la", "ls"),
    ("grep -r 'def union' /testbed/django/db/models", "grep"),
    ("/usr/bin/find . -name '*.py'", "find"),
])
def test_a_plain_command_is_labelled_by_its_program(command, label):
    assert LABELLER.label(command) == label


@pytest.mark.parametrize("command, label", [
    ("cd /testbed && cat astropy/io/fits/diff.py", "cat"),
    ("cd testbed && cd astropy && grep -rn foo .", "grep"),
    ("PYTHONPATH=. DJANGO_SETTINGS_MODULE=x ls tests", "ls"),
    ("timeout 60 git log --oneline", "git"),
    ("timeout -s KILL 10s find . -name x", "find"),
    ("sudo apt-get install -y vim", "apt-get"),
    ("cd /testbed && sudo FOO=1 timeout 5 git status", "git"),
    ("cd /testbed", "cd"),
])
def test_cd_env_assignments_timeout_and_sudo_are_stripped(command, label):
    assert LABELLER.label(command) == label


@pytest.mark.parametrize("command, label", [
    ("grep -rn 'a | b' . | head -20", "grep"),
    ("find . -name '*.py' | xargs grep foo", "find"),
    ("pip install pyerfa && pip install astropy", "pip"),
    ("git status; ls", "git"),
    ("ls missing || echo 'no && such'", "ls"),
    ("# look around first\nls -la", "ls"),
    ("cat 'unterminated && quote", "cat"),
])
def test_the_first_program_of_a_pipe_or_chain_gives_the_label(command, label):
    assert LABELLER.label(command) == label


@pytest.mark.parametrize("command, label", [
    ("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "submit"),
    ("git diff -- a.py > patch.txt && echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt", "submit"),
    ("sed -i 's/a/b/' astropy/io/ascii/html.py", "sed_edit"),
    ("cd testbed && sed -i.bak '/x/d' f.py", "sed_edit"),
    ("sed --in-place 's/a/b/' f.py", "sed_edit"),
    ("sed -n '1,20p' f.py", "sed"),
    ("cat > test_qdp.py <<EOF\nimport os\nls -la\nEOF", "write_file"),
    ("cat <<'EOF' > reproduce.py\nprint(1)\nEOF\npython reproduce.py", "write_file"),
    ("echo 'print(1)' > reproduce.py", "write_file"),
    ("echo -e 'a\\nb' >> notes.txt", "write_file"),
    ("printf 'x' | tee out.py", "write_file"),
    ("echo hello", "echo"),
    ("pytest tests/test_x.py -q", "pytest"),
    ("python -m pytest -x tests", "pytest"),
    ("cd /testbed && python3 -m pytest tests", "pytest"),
    ("python reproduce.py", "python"),
    ("python3 -c 'import astropy'", "python"),
    ("/testbed/venv/bin/python verify.py", "python"),
    ("python3 - <<END\nprint(1)\nEND", "python"),
    ("./reproduce.py", "python"),
    ("python3.9 setup.py build_ext --inplace", "python"),
])
def test_overrides_give_the_b3_actions_their_own_labels(command, label):
    assert LABELLER.label(command) == label


def test_sed_edit_write_file_and_patch_are_the_edit_labels():
    assert LABELLER.edit_labels == {"sed_edit", "write_file", "patch"}
    assert LABELLER.name == "rule_based"


@pytest.mark.parametrize("command, label", [
    ("TMP_DIR=$(mktemp -d /testbed/XXXXXX) && pip install pyerfa", "pip"),
    ("(\ncd /testbed && git status\n)", "git"),
    ("./test_qdp_lowercase.sh", "bash"),
    ("bash run.sh", "bash"),
    ("sh -c 'ls'", "bash"),
])
def test_command_substitutions_subshells_and_shell_scripts(command, label):
    assert LABELLER.label(command) == label


@pytest.mark.parametrize("command, label", [
    ("export TMPDIR=/testbed/tmp && mkdir -p $TMPDIR", "mkdir"),
    ("FOO=1 && ls", "ls"),
    ("export PATH=$PATH:/x; cd /testbed && pip install -e .", "pip"),
    ("export TMPDIR=/tmp", "export"),
])
def test_a_command_that_only_sets_environment_variables_is_stripped_like_cd(command, label):
    assert LABELLER.label(command) == label


def test_patch_with_a_heredoc_is_labelled_patch():
    assert LABELLER.label("patch ./astropy/io/fits/diff.py <<EOF\n--- a/diff.py\n+++ b/diff.py\nEOF") == "patch"
