"""Render a task's prompt for one case and build the provider request body."""

from __future__ import annotations

import re
from typing import Any

from .domain import Case, ModelSpec, TaskSpec

_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


class PromptError(Exception):
    pass


def placeholders(template: str) -> set[str]:
    return set(_PLACEHOLDER.findall(template))


def render(template: str, values: dict[str, Any]) -> str:
    missing = sorted(placeholders(template) - values.keys())
    if missing:
        raise PromptError("missing input for " + ", ".join("{{" + m + "}}" for m in missing))
    return _PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), template)


def messages_for(task: TaskSpec, case: Case) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": render(task.prompt.system, case.input)},
        {"role": "user", "content": render(task.prompt.user, case.input)},
    ]


def missing_inputs(task: TaskSpec, cases: list[Case]) -> list[str]:
    """Problems that would make a run fail on the first call, found before any money is spent."""
    needed = placeholders(task.prompt.system) | placeholders(task.prompt.user)
    problems = []
    for case in cases:
        missing = sorted(needed - case.input.keys())
        if missing:
            problems.append(f"{case.id}: no input for {', '.join(missing)}")
    return problems


def request_body(model: ModelSpec, messages: list[dict[str, str]], schema: dict[str, Any], schema_name: str) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model.deployment,
        "messages": messages,
        "max_completion_tokens": model.max_output_tokens,
    }
    if model.reasoning_effort:
        body["reasoning_effort"] = model.reasoning_effort
    if model.temperature is not None:
        body["temperature"] = model.temperature
    if model.structured_output == "json_schema":
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": schema_name, "strict": True, "schema": schema},
        }
    elif model.structured_output == "json_object":
        body["response_format"] = {"type": "json_object"}
    return body


def schema_name(task: TaskSpec) -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", task.name.lower()).strip("_")
    return (slug or "output")[:64]
