# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The rule-based labeller: commands in, Action vocabulary labels out. Most commands are taken from
the recorded mini-swe-agent trajectories.
"""

import pytest

from agent.labelling import VOCABULARY
from agent.labelling.bash_parsing import split_command
from agent.labelling.rule_based import RuleBasedLabeller

LABELLER = RuleBasedLabeller()


def label(command: str) -> str:
    return LABELLER.labels([command])[0]


@pytest.mark.parametrize("command, expected", [
    ("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "submit"),
    ("git diff -- a.py > patch.txt && echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt", "submit"),
    ("sed -i 's/a/b/' astropy/io/ascii/html.py", "edit_file"),
    ("sed -i's/start_line = 3/start_line = 2/' astropy/io/ascii/rst.py", "edit_file"),
    ("sed --in-place 's/a/b/' f.py", "edit_file"),
    ("patch ./astropy/io/fits/diff.py <<'EOF'\n--- a/diff.py\n+++ b/diff.py\nEOF", "edit_file"),
    ("git apply fix.patch", "edit_file"),
    ("python -c \"open('x.py', 'w').write('print(1)')\"", "edit_file"),
    ("vim testbed/astropy/coordinates/sky_coordinate.py", "edit_file"),
    ("cat > test_qdp.py <<EOF\nimport os\nls -la\nEOF", "write_file"),
    ("echo 'print(1)' > reproduce.py", "write_file"),
    ("echo -e 'a\\nb' >> notes.txt", "write_file"),
    ("printf 'x' | tee out.py", "write_file"),
    ("touch astropy/new.py", "write_file"),
    ("pytest tests/test_x.py -q", "run_tests"),
    ("cd /testbed && python3 -m pytest tests", "run_tests"),
    ("python tests/runtests.py model_fields", "run_tests"),
    ("python reproduce.py", "run_python"),
    ("python3 -c 'import astropy'", "run_python"),
    ("/testbed/venv/bin/python verify.py", "run_python"),
    ("python3 - <<END\nprint(1)\nEND", "run_python"),
    ("./reproduce.py", "run_python"),
    ("./test_qdp_lowercase.sh", "run_script"),
    ("bash run.sh", "run_script"),
    ("pip install --target=/testbed/venv numpy==1.23.5 pyerfa==2.0.0.1", "install"),
    ("cd /testbed && python setup.py build_ext --inplace", "install"),
    ("python -m pip install -e .", "install"),
    ("apt-get install sudo", "install"),
    ("git diff -- treeherder/model/models.py > patch.txt", "git"),
    ("git checkout astropy/io/ascii/qdp.py", "git"),
    ("rm -rf build", "file_ops"),
    ("mkdir -p /testbed/tmp", "file_ops"),
    ("grep -r \"separability_matrix\" /testbed", "search_dir"),
    ("grep -rn 'def union' .", "search_dir"),
    ("grep foo *.py", "search_dir"),
    ("grep foo a.py b.py", "search_dir"),
    ("git grep -l \"def separability_matrix\" testbed/astropy/modeling", "search_dir"),
    ("grep -n 'raise ValueError' astropy/io/ascii/qdp.py", "search_file"),
    ("grep -A 25 'def _read_table_qdp' astropy/io/ascii/qdp.py", "search_file"),
    ("cat astropy/io/ascii/qdp.py | grep -A 10 'def _read_table_qdp'", "search_file"),
    ("find testbed -name separable.py", "find_file"),
    ("find . -type d -name tests", "find_file"),
    ("cat testbed/astropy/modeling/separable.py", "view_file"),
    ("cd testbed && sed -n '1,30p' cds.py", "view_file"),
    ("head -50 setup.py", "view_file"),
    ("ls -la", "list_dir"),
    ("find . -type d", "list_dir"),
    ("which python", "inspect_env"),
    ("pip list | grep astropy", "inspect_env"),
    ("python --version", "inspect_env"),
    ("echo $PYTHONPATH", "inspect_env"),
    ("man memoryview", "other"),
])
def test_each_vocabulary_label_from_its_commands(command, expected):
    assert label(command) == expected


@pytest.mark.parametrize("command, expected", [
    ("cd /testbed && cat astropy/io/fits/diff.py", "view_file"),
    ("PYTHONPATH=. DJANGO_SETTINGS_MODULE=x ls tests", "list_dir"),
    ("timeout 60 git log --oneline", "git"),
    ("cd /testbed && sudo FOO=1 timeout 5 git status", "git"),
    ("env PYTHONPATH=. nohup python r.py", "run_python"),
    ("export TMPDIR=/testbed/tmp && mkdir -p $TMPDIR", "file_ops"),
    ("source testbed_venv/bin/activate && python r.py", "run_python"),
    ("echo '---' && ls", "list_dir"),
    ("cd /testbed", "other"),
    ("echo \"No changes to submit.\"", "other"),
    ("exit", "other"),
])
def test_setup_and_noise_are_not_actions(command, expected):
    assert label(command) == expected


@pytest.mark.parametrize("command, expected", [
    ("cat << 'EOF' > /testbed/reproduce.py && python /testbed/reproduce.py\nprint(1)\nEOF", "write_file"),
    ("pip install erfa && python test_separability.py", "run_python"),
    ("python repro.py && echo \"---\" && sed -n '1,20p' x.py", "run_python"),
    ("cd x && sed -i 's/a/b/' f.py && python -m pytest", "edit_file"),
    ("python -m venv v && source v/bin/activate && pip install astropy", "install"),
    ("git show astropy/modeling/separable.py | grep -h \"@separable\"", "git"),
    ("ls -R | grep Media", "list_dir"),
    ("grep -rn 'a | b' . | head -20", "search_dir"),
])
def test_a_turn_that_does_several_things_gets_its_highest_priority_action(command, expected):
    assert label(command) == expected


@pytest.mark.parametrize("command, expected", [
    ("find . -name '*.py' | xargs grep foo", "search_dir"),
    ("find ./astropy/io/fits/ -name \"*.py\" -exec grep -l \"class FITSDiff\" {} \\;", "search_dir"),
    ("find . -name '*.pyc' -exec rm {} +", "file_ops"),
    ("cat <<EOF | python -\nprint(1)\nEOF", "run_python"),
    ("echo y | pip uninstall astropy", "install"),
    ("sh -c 'ls'", "list_dir"),
    ("(\ncd /testbed && git status\n)", "git"),
])
def test_pipes_xargs_exec_and_fed_input(command, expected):
    assert label(command) == expected


@pytest.mark.parametrize("command, expected", [
    ("find. -name \"*.py\"", "find_file"),
    ("ack-grep'memoryview' django", "search_dir"),
    ("ack-grep'storage\\.open' django/db/models/fields/files.py", "search_file"),
    ("grep -n'memoryview' django/db/models/fields/__init__.py", "search_file"),
    ("grep -r'memoryview' django/contrib/gis/geos/", "search_dir"),
])
def test_a_missing_space_does_not_hide_the_program(command, expected):
    assert label(command) == expected


def test_redirections_are_not_arguments():
    grep, = split_command("grep -n foo a.py 2>/dev/null")
    assert grep.words == ["grep", "-n", "foo", "a.py"] and grep.outputs == []
    cat, = split_command("cat f.py 2>&1")
    assert cat.words == ["cat", "f.py"] and cat.outputs == []
    assert label("grep -n foo a.py 2>/dev/null") == "search_file"
    assert label("cat f.py > /dev/null") == "view_file"
    written, = split_command("python r.py > out.txt")
    assert written.words == ["python", "r.py"] and written.outputs == ["out.txt"]


def test_every_label_is_in_the_vocabulary_and_an_empty_command_is_no_action():
    assert LABELLER.labels(["ls", "", "  ", "pytest -q", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]) == [
        "list_dir", "no_action", "no_action", "run_tests", "submit",
    ]
    assert LABELLER.vocabulary == set(VOCABULARY)


def test_edit_file_and_write_file_are_the_edit_labels():
    assert LABELLER.edit_labels == {"edit_file", "write_file"}
    assert LABELLER.name == "rule_based"
