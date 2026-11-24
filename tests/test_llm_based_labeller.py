# SPDX-FileCopyrightText: Copyright (c) 1993-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
The LLM-based labeller, with the model stubbed out through `classify_one`: no GPU, no weights.
"""

import json

import pytest

from agent.labelling import VOCABULARY, build_labeller, llm_based_directory
from agent.labelling.llm_based import (
    Classification, LLMBasedLabeller, Taxonomy, local_classify_one, parse_reply, system_prompt,
)
from agent.labelling.vocabulary import highest_priority


class StubModel:
    """`classify_one` that answers from a dict (command -> Classification, or an Exception to
    raise) and records what it was asked."""

    def __init__(self, answers):
        self.answers, self.asked = answers, []

    def __call__(self, command, taxonomy):
        self.asked.append(command)
        answer = self.answers[command]
        if isinstance(answer, Exception):
            raise answer
        return answer


def labeller(tmp_path, answers):
    stub = StubModel(answers)
    return LLMBasedLabeller(tmp_path, classify_one=stub), stub


def test_labels_come_from_the_model_and_are_cached_per_model(tmp_path):
    first, stub = labeller(tmp_path, {"cat a.py": Classification("view_file"), "ls": Classification("list_dir")})
    assert first.labels(["cat a.py", "ls", "cat a.py"]) == ["view_file", "list_dir", "view_file"]
    assert sorted(stub.asked) == ["cat a.py", "ls"]  # each distinct command once
    cache = json.loads((tmp_path / "cache_Qwen2.5-7B-Instruct.json").read_text())
    assert cache == {"cat a.py": "view_file", "ls": "list_dir"}

    second, stub = labeller(tmp_path, {})
    assert second.labels(["ls", "cat a.py"]) == ["list_dir", "view_file"]
    assert stub.asked == []  # nothing new: the model is never called (or loaded)


def test_submit_and_empty_commands_are_decided_by_rule(tmp_path):
    labelled, stub = labeller(tmp_path, {})
    assert labelled.labels(["git diff > p.txt && echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", ""]) == ["submit", "no_action"]
    assert stub.asked == []


def test_a_failed_classification_is_other_and_retried_on_the_next_run(tmp_path):
    first, _ = labeller(tmp_path, {"ls": ConnectionError("down"), "pwd": Classification("inspect_env")})
    assert first.labels(["ls", "pwd"]) == ["other", "inspect_env"]
    assert "ls" not in json.loads((tmp_path / "cache_Qwen2.5-7B-Instruct.json").read_text())

    second, stub = labeller(tmp_path, {"ls": Classification("list_dir")})
    assert second.labels(["ls", "pwd"]) == ["list_dir", "inspect_env"]
    assert stub.asked == ["ls"]


def test_an_unlisted_category_not_flagged_new_is_other(tmp_path):
    labelled, _ = labeller(tmp_path, {"ls": Classification("browse_files")})
    assert labelled.labels(["ls"]) == ["other"]
    assert Taxonomy.load(tmp_path / "taxonomy.json").added == {}


def test_an_added_category_is_recorded_for_review(tmp_path):
    labelled, _ = labeller(tmp_path, {
        "python bench.py": Classification("Run Benchmark", new=True, description="Time code", closest="run_python"),
        "python bench2.py": Classification("run_benchmark", new=True, description="other words", closest="run_python"),
        "python r.py": Classification("run_python"),
    })
    assert labelled.labels(["python bench.py", "python bench2.py", "python r.py"]) == [
        "run_benchmark", "run_benchmark", "run_python",
    ]
    taxonomy = json.loads((tmp_path / "taxonomy.json").read_text())
    assert taxonomy["added"] == {"run_benchmark": {
        "description": "Time code", "example": "python bench.py", "closest": "run_python", "count": 2,
    }}
    assert taxonomy["aliases"] == {}


def test_a_new_category_that_already_exists_is_that_category(tmp_path):
    labelled, _ = labeller(tmp_path, {"ls": Classification("List Dir", new=True, description="x", closest="other")})
    assert labelled.labels(["ls"]) == ["list_dir"]
    assert Taxonomy.load(tmp_path / "taxonomy.json").added == {}


def test_an_alias_folds_an_added_category_without_reclassifying(tmp_path):
    first, _ = labeller(tmp_path, {
        "python bench.py": Classification("run_benchmark", new=True, description="Time code", closest="run_python"),
    })
    assert first.labels(["python bench.py"]) == ["run_benchmark"]
    path = tmp_path / "taxonomy.json"
    taxonomy = json.loads(path.read_text())
    taxonomy["aliases"] = {"run_benchmark": "run_python"}  # the reviewer's merge
    path.write_text(json.dumps(taxonomy))

    second, stub = labeller(tmp_path, {})
    assert second.labels(["python bench.py"]) == ["run_python"]
    assert stub.asked == []
    assert "run_benchmark" not in second.taxonomy.categories()


def test_added_categories_rank_just_above_other():
    taxonomy = Taxonomy(added={"run_benchmark": {"description": "Time code", "example": "", "closest": "", "count": 0}})
    assert list(taxonomy.categories())[-2:] == ["run_benchmark", "other"]
    assert highest_priority(["other", "run_benchmark"]) == "run_benchmark"
    assert highest_priority(["inspect_env", "run_benchmark"]) == "inspect_env"


def test_the_prompt_lists_the_categories_in_priority_order_with_the_rules():
    prompt = system_prompt(Taxonomy())
    positions = [prompt.index(f"- {label}: ") for label in VOCABULARY]
    assert positions == sorted(positions)
    assert "highest-priority" in prompt
    assert 'use "other"' in prompt and "Only if" in prompt


@pytest.mark.parametrize("reply, expected", [
    ('{"category": "view_file"}', Classification("view_file")),
    ('```json\n{"category": "view_file"}\n```', Classification("view_file")),
    ('{"category": "run_benchmark", "new": true, "description": "Time code", "closest": "run_python"}',
     Classification("run_benchmark", True, "Time code", "run_python")),
])
def test_replies_are_parsed(reply, expected):
    assert parse_reply(reply) == expected


def test_a_reply_that_is_not_json_is_a_failure(tmp_path):
    labelled = LLMBasedLabeller(tmp_path, classify_one=local_classify_one(lambda system, user: "I think view_file"))
    assert labelled.labels(["cat a.py"]) == ["other"]
    assert not (tmp_path / "cache_Qwen2.5-7B-Instruct.json").exists() or "cat a.py" not in json.loads(
        (tmp_path / "cache_Qwen2.5-7B-Instruct.json").read_text()
    )


def test_build_labeller_puts_the_llm_based_files_in_one_shared_place(tmp_path):
    built = build_labeller("llm_based", tmp_path)
    assert built.name == "llm_based" and built.directory == llm_based_directory(tmp_path)
    assert built.directory == tmp_path / "trajectory_analysis" / "llm_based"
    assert build_labeller("rule_based").name == "rule_based"
    with pytest.raises(ValueError, match="unknown labeller"):
        build_labeller("nope")
