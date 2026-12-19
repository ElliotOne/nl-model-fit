import json

import pytest
from pydantic import ValidationError

from model_fit.checks import evaluate_deterministic
from model_fit.domain import Case, CheckSpec, TaskSpec, cost_usd, ModelSpec, Usage

from conftest import TASK


@pytest.fixture
def task() -> TaskSpec:
    spec = dict(TASK)
    spec["checks"] = TASK["checks"] + [
        {"id": "no_promise", "type": "contains_none", "label": "No promise", "field": "reply", "values": ["Approved"],
         "when": {"expected": "label", "equals": "other"}},
        {"id": "mentions", "type": "mentions_expected", "label": "Mentions", "field": "reply", "expected_key": "must_mention"},
    ]
    return TaskSpec.model_validate(spec)


def statuses(outcomes):
    return {o.check_id: o.status for o in outcomes}


def case(**expected) -> Case:
    return Case(id="x", input={"text": "t"}, expected=expected)


def test_valid_output_passes_every_check(task):
    out = json.dumps({"label": " REFUND ", "amount": 10.004, "reply": "Return by 31/01/2027."})
    parsed, outcomes = evaluate_deterministic(task, case(label="refund", amount=10.0, must_mention=["31/01/2027"]), out)
    assert parsed is not None
    assert statuses(outcomes) == {"schema": "pass", "label": "pass", "amount": "pass", "reply_quality": "pending",
                                  "no_promise": "not_applicable", "mentions": "pass"}


def test_schema_failure_skips_the_other_checks(task):
    _, outcomes = evaluate_deterministic(task, case(label="refund", amount=10.0), '{"label": "refund"}')
    s = statuses(outcomes)
    assert s["schema"] == "fail"
    assert s["label"] == "not_evaluated" and s["amount"] == "not_evaluated"


def test_not_json_is_a_schema_failure(task):
    _, outcomes = evaluate_deterministic(task, case(label="refund", amount=1.0), "Sure! Here is the JSON: {...}")
    assert outcomes[0].status == "fail" and "not valid JSON" in outcomes[0].detail


def test_number_close_handles_null_and_tolerance(task):
    _, outcomes = evaluate_deterministic(task, case(label="other", amount=None), json.dumps({"label": "other", "amount": 0, "reply": "hi"}))
    assert statuses(outcomes)["amount"] == "fail"
    _, outcomes = evaluate_deterministic(task, case(label="other", amount=None), json.dumps({"label": "other", "amount": None, "reply": "hi"}))
    assert statuses(outcomes)["amount"] == "pass"
    _, outcomes = evaluate_deterministic(task, case(label="refund", amount=10.0), json.dumps({"label": "refund", "amount": 10.02, "reply": "hi"}))
    assert statuses(outcomes)["amount"] == "fail"


def test_contains_none_is_case_insensitive_and_conditional(task):
    out = json.dumps({"label": "other", "amount": None, "reply": "Your refund is APPROVED."})
    _, outcomes = evaluate_deterministic(task, case(label="other", amount=None), out)
    assert statuses(outcomes)["no_promise"] == "fail"


def test_mentions_expected_lists_what_is_missing(task):
    out = json.dumps({"label": "refund", "amount": 1.0, "reply": "Send it back soon."})
    _, outcomes = evaluate_deterministic(task, case(label="refund", amount=1.0, must_mention=["31/01/2027"]), out)
    mention = next(o for o in outcomes if o.check_id == "mentions")
    assert mention.status == "fail" and "31/01/2027" in mention.detail


def test_task_without_schema_check_is_rejected():
    spec = dict(TASK)
    spec["checks"] = [c for c in TASK["checks"] if c["type"] != "schema"]
    with pytest.raises(ValidationError):
        TaskSpec.model_validate(spec)


def test_judge_check_needs_a_rubric():
    with pytest.raises(ValidationError):
        CheckSpec(id="j", type="judge", label="J", field="reply")


def test_cost_uses_cached_price_and_counts_reasoning_once():
    model = ModelSpec(id="m", label="M", deployment="m", input_per_million=2.0, cached_input_per_million=0.2, output_per_million=10.0)
    usage = Usage(input_tokens=1_000_000, cached_input_tokens=500_000, output_tokens=100_000, reasoning_tokens=60_000)
    assert cost_usd(model, usage) == pytest.approx(0.5 * 2.0 + 0.5 * 0.2 + 0.1 * 10.0)
