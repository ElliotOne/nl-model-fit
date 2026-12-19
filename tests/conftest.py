from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

import pytest

from model_fit.domain import Usage
from model_fit.provider import ProviderReply
from model_fit.workspace import Workspace

TASK: dict[str, Any] = {
    "name": "Tiny triage",
    "prompt": {"system": "Classify the message.", "user": "Message: {{text}}"},
    "output_schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["label", "amount", "reply"],
        "properties": {
            "label": {"type": "string"},
            "amount": {"type": ["number", "null"]},
            "reply": {"type": "string"},
        },
    },
    "checks": [
        {"id": "schema", "type": "schema", "label": "Valid output"},
        {"id": "label", "type": "equals", "label": "Label", "field": "label", "normalize": "lower"},
        {"id": "amount", "type": "number_close", "label": "Amount", "field": "amount", "tolerance": 0.01},
        {"id": "reply_quality", "type": "judge", "label": "Reply", "field": "reply", "rubric": "Polite."},
    ],
    "gate": {"repetitions": 2, "min_pass_rate": 0.6, "min_consistency": 0.5, "judge_min_labels": 2, "judge_min_agreement": 0.5},
    "baseline_model": "big",
}

CASES = [
    {"id": "c1", "input": {"text": "refund 10"}, "expected": {"label": "refund", "amount": 10.0}, "tags": ["critical"]},
    {"id": "c2", "input": {"text": "hello"}, "expected": {"label": "other", "amount": None}},
    {"id": "c3", "input": {"text": "refund 5"}, "expected": {"label": "refund", "amount": 5.0}},
]

MODELS = {
    "provider": {"endpoint": "https://example.test/openai/v1/", "auth": "key", "max_retries": 0},
    "prices_checked": "test prices",
    "models": [
        {"id": "big", "label": "Big", "deployment": "big", "input_per_million": 10, "output_per_million": 40},
        {"id": "small", "label": "Small", "deployment": "small", "input_per_million": 1, "output_per_million": 4},
        {"id": "judge", "label": "Judge", "deployment": "judge", "input_per_million": 2, "output_per_million": 8},
    ],
    "judge": {"model": "judge"},
    "budget_usd": 5,
}


def make_workspace(root: Path, task: dict | None = None, cases: list | None = None, models: dict | None = None) -> Workspace:
    root.mkdir(parents=True, exist_ok=True)
    (root / "task.json").write_text(json.dumps(task or TASK), encoding="utf-8")
    (root / "cases.jsonl").write_text("\n".join(json.dumps(c) for c in (cases or CASES)) + "\n", encoding="utf-8")
    (root / "models.json").write_text(json.dumps(models or MODELS), encoding="utf-8")
    return Workspace(root, environ={})


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    return make_workspace(tmp_path / "ws")


def correct_answer(text: str) -> dict:
    match = re.search(r"refund (\d+)", text)
    if match:
        return {"label": "refund", "amount": float(match.group(1)), "reply": "Thanks, we will look at it."}
    return {"label": "other", "amount": None, "reply": "Thanks for your message."}


class FakeProvider:
    """Answers like a model would. `behaviour(deployment, text, call_number)` can change the answer."""

    def __init__(self, behaviour: Callable[[str, str, int], dict | str | ProviderReply] | None = None, judge_verdict: str = "nice") -> None:
        self.behaviour = behaviour
        self.judge_verdict = judge_verdict
        self.calls: list[dict] = []

    async def complete(self, body: dict) -> ProviderReply:
        self.calls.append(body)
        deployment = body["model"]
        user = body["messages"][-1]["content"]
        if body.get("response_format", {}).get("json_schema", {}).get("name") == "judge_verdict":
            text = json.dumps({"verdict": self.judge_verdict, "reason": "Meets the rubric." if self.judge_verdict == "nice" else "Rude."})
            return ProviderReply(status="ok", http_status=200, text=text, usage=Usage(input_tokens=200, output_tokens=20), latency_ms=50, attempts=1)
        answer: dict | str | ProviderReply = correct_answer(user)
        if self.behaviour is not None:
            answer = self.behaviour(deployment, user, len(self.calls))
        if isinstance(answer, ProviderReply):
            return answer
        text = answer if isinstance(answer, str) else json.dumps(answer)
        latency = {"big": 900.0, "small": 300.0}.get(deployment, 100.0)
        return ProviderReply(status="ok", http_status=200, text=text, usage=Usage(input_tokens=1000, output_tokens=100), latency_ms=latency, attempts=1)
