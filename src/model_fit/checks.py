"""Deterministic checks: plain code decides whether an output meets the contract.

The schema check runs first. If the output is not valid JSON that matches the schema, the other
checks are not evaluated, because they would be reading fields that may not exist.
"""

from __future__ import annotations

import json
import math
from typing import Any, Literal

from jsonschema import Draft202012Validator
from pydantic import BaseModel

from .domain import Case, CheckSpec, TaskSpec

Status = Literal["pass", "fail", "not_applicable", "not_evaluated", "advisory_pass", "advisory_fail", "pending"]


class CheckOutcome(BaseModel):
    check_id: str
    label: str
    type: str
    status: Status
    detail: str = ""

    @property
    def counted(self) -> bool:
        return self.status in ("pass", "fail")


def parse_output(text: str | None) -> tuple[dict[str, Any] | None, str | None]:
    if text is None or not text.strip():
        return None, "the model returned no content"
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"not valid JSON ({exc.msg} at character {exc.pos})"
    if not isinstance(value, dict):
        return None, "the output is JSON but not an object"
    return value, None


def _normalise(value: Any, how: str) -> Any:
    if not isinstance(value, str):
        return value
    if how == "none":
        return value
    value = " ".join(value.split())
    if how == "lower":
        return value.casefold()
    if how == "upper":
        return value.upper()
    return value


def _show(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= 80 else text[:77] + "..."


def applies(check: CheckSpec, case: Case) -> bool:
    if check.when is None:
        return True
    return case.expected.get(check.when.expected) == check.when.equals


def evaluate_deterministic(task: TaskSpec, case: Case, text: str | None) -> tuple[dict[str, Any] | None, list[CheckOutcome]]:
    """Run every non-judge check. Judge checks are returned as 'pending' for the judge step to fill."""
    outcomes: list[CheckOutcome] = []
    parsed, parse_error = parse_output(text)
    schema_errors: list[str] = []
    if parsed is not None:
        validator = Draft202012Validator(task.output_schema)
        schema_errors = [
            f"{'/'.join(str(p) for p in err.path) or 'output'}: {err.message}"
            for err in sorted(validator.iter_errors(parsed), key=lambda e: list(e.path))
        ]
    contract_ok = parsed is not None and not schema_errors

    for check in task.checks:
        def outcome(status: Status, detail: str = "") -> CheckOutcome:
            return CheckOutcome(check_id=check.id, label=check.label, type=check.type, status=status, detail=detail)

        if check.type == "schema":
            if parse_error:
                outcomes.append(outcome("fail", parse_error))
            elif schema_errors:
                outcomes.append(outcome("fail", "; ".join(schema_errors[:3])))
            else:
                outcomes.append(outcome("pass", "valid JSON that matches the schema"))
            continue
        if not applies(check, case):
            outcomes.append(outcome("not_applicable", "does not apply to this case"))
            continue
        if not contract_ok:
            outcomes.append(outcome("not_evaluated", "skipped because the schema check failed"))
            continue
        assert parsed is not None
        if check.type == "judge":
            outcomes.append(outcome("pending", "waiting for the judge"))
            continue
        outcomes.append(_field_check(check, case, parsed))
    return parsed, outcomes


def _field_check(check: CheckSpec, case: Case, parsed: dict[str, Any]) -> CheckOutcome:
    assert check.field is not None

    def result(ok: bool, detail: str) -> CheckOutcome:
        return CheckOutcome(check_id=check.id, label=check.label, type=check.type, status="pass" if ok else "fail", detail=detail)

    if check.field not in parsed:
        return result(False, f"the output has no '{check.field}' field")
    actual = parsed[check.field]

    if check.type == "equals":
        if check.field not in case.expected:
            return CheckOutcome(check_id=check.id, label=check.label, type=check.type, status="not_applicable", detail="the case has no expected value for this field")
        expected = case.expected[check.field]
        ok = _normalise(actual, check.normalize) == _normalise(expected, check.normalize)
        return result(ok, f"expected {_show(expected)}, got {_show(actual)}")

    if check.type == "number_close":
        if check.field not in case.expected:
            return CheckOutcome(check_id=check.id, label=check.label, type=check.type, status="not_applicable", detail="the case has no expected value for this field")
        expected = case.expected[check.field]
        if expected is None or actual is None:
            return result(expected is None and actual is None, f"expected {_show(expected)}, got {_show(actual)}")
        if not isinstance(actual, (int, float)) or isinstance(actual, bool) or not math.isfinite(actual):
            return result(False, f"expected a number, got {_show(actual)}")
        ok = abs(float(actual) - float(expected)) <= check.tolerance + 1e-9
        return result(ok, f"expected {expected} ± {check.tolerance}, got {actual}")

    if check.type == "contains_none":
        text = str(actual).casefold()
        found = [v for v in check.values if v.casefold() in text]
        return result(not found, "found " + ", ".join(f'"{f}"' for f in found) if found else "none of the blocked phrases appear")

    if check.type == "mentions_expected":
        assert check.expected_key is not None
        wanted = case.expected.get(check.expected_key) or []
        if not wanted:
            return CheckOutcome(check_id=check.id, label=check.label, type=check.type, status="not_applicable", detail="nothing has to be mentioned in this case")
        text = str(actual).casefold()
        missing = [w for w in wanted if w.casefold() not in text]
        return result(not missing, "missing " + ", ".join(f'"{m}"' for m in missing) if missing else "mentions " + ", ".join(f'"{w}"' for w in wanted))

    raise ValueError(f"unknown check type {check.type}")
