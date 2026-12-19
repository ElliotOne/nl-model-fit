import json

import pytest

from model_fit.evaluation import evaluate_run
from model_fit.provider import ReplyCache
from model_fit.report import check_gate, decision_markdown, write_gate
from model_fit.runner import RunRequest, execute_run
from model_fit.workspace import Workspace, WorkspaceError, parse_csv, parse_jsonl

from conftest import FakeProvider


def test_csv_import_keeps_types_and_tags():
    text = "id,tags,input.text,expected.label,expected.amount,expected.flag\nr1,critical;refund,refund 3,refund,3.5,true\nr2,,hi,other,,false\n"
    report = parse_csv(text)
    assert report.ok
    first, second = report.cases
    assert first.tags == ["critical", "refund"] and first.expected == {"label": "refund", "amount": 3.5, "flag": True}
    assert second.expected["amount"] is None and second.expected["flag"] is False and second.input == {"text": "hi"}


def test_csv_rejects_unknown_columns_and_missing_id():
    assert not parse_csv("name\nx\n").ok
    assert "unknown columns" in parse_csv("id,colour\n1,red\n").errors[0]


def test_jsonl_reports_line_numbers_and_duplicates():
    report = parse_jsonl('{"id": "a", "input": {}, "expected": {}}\n{"id": "a", "input": {}, "expected": {}}\n{"id": "b"}\n')
    assert any("line 3" in e for e in report.errors)
    assert any("duplicate case id: a" in e for e in report.errors)


def test_import_append_refuses_existing_ids(workspace):
    report = parse_jsonl('{"id": "c1", "input": {"text": "x"}, "expected": {}}\n')
    with pytest.raises(WorkspaceError):
        workspace.import_cases(report, "append")
    assert len(workspace.import_cases(report, "replace")) == 1


def test_env_overrides_endpoint_but_not_the_file(tmp_path, workspace):
    ws = Workspace(workspace.root, environ={"MODELFIT_FOUNDRY_ENDPOINT": "https://real.test/openai/v1"})
    assert ws.load_models().provider.endpoint == "https://real.test/openai/v1/"
    assert "example.test" in (workspace.root / "models.json").read_text()


async def _evaluated(workspace):
    manifest = await execute_run(workspace, RunRequest(model_ids=["big", "small"], repetitions=2), FakeProvider(),
                                 cache=ReplyCache(workspace.cache_dir))
    return evaluate_run(workspace.load_run(manifest.run_id), workspace.load_labels())


async def test_gate_passes_then_goes_stale_when_the_prompt_changes(workspace):
    ev = await _evaluated(workspace)
    write_gate(workspace, ev)
    assert check_gate(workspace).exit_code == 0
    assert check_gate(workspace, deployment="small").exit_code == 0
    assert check_gate(workspace, deployment="big").exit_code == 1

    task = json.loads(workspace.task_path.read_text())
    task["prompt"]["system"] += " Be brief."
    workspace.task_path.write_text(json.dumps(task))
    result = check_gate(workspace)
    assert result.exit_code == 2 and "prompt" in result.messages[0]


async def test_gate_goes_stale_when_cases_change(workspace):
    write_gate(workspace, await _evaluated(workspace))
    with workspace.cases_path.open("a") as handle:
        handle.write(json.dumps({"id": "c4", "input": {"text": "refund 1"}, "expected": {"label": "refund", "amount": 1.0}}) + "\n")
    result = check_gate(workspace)
    assert result.exit_code == 2 and "cases" in result.messages[0]


def test_missing_gate_file_fails(workspace):
    assert check_gate(workspace).exit_code == 1


async def test_decision_record_names_the_model_and_the_evidence(workspace):
    text = decision_markdown(await _evaluated(workspace), workspace)
    assert "Use **Small** (deployment `small`)" in text
    assert "90% cheaper per case than the baseline, Big" in text
    assert "| Model | Nice |" in text and "Dataset hash" in text and "test prices" in text
