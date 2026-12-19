"""Typed contracts for tasks, cases, models and run records.

Everything that crosses a boundary (files on disk, model requests, the UI) is one of these models,
so a malformed task or case is rejected when it is loaded rather than halfway through a run.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CheckType = Literal["schema", "equals", "number_close", "contains_none", "mentions_expected", "judge"]
Verdict = Literal["nice", "naughty", "checked_twice", "error"]


def canonical_hash(value: Any) -> str:
    """SHA-256 of a value's canonical JSON form: the same content always gives the same hash."""
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------------------------- task


class Condition(Strict):
    """Apply a check only to cases whose expected value for `expected` equals `equals`."""

    expected: str
    equals: Any


class CheckSpec(Strict):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    type: CheckType
    label: str
    field: str | None = None
    normalize: Literal["none", "trim", "lower", "upper"] = "trim"
    tolerance: float = Field(default=0.0, ge=0)
    values: list[str] = Field(default_factory=list)
    expected_key: str | None = None
    when: Condition | None = None
    rubric: str | None = None

    @model_validator(mode="after")
    def _required_settings(self) -> CheckSpec:
        if self.type != "schema" and not self.field:
            raise ValueError(f"check '{self.id}': type '{self.type}' needs a field")
        if self.type == "contains_none" and not self.values:
            raise ValueError(f"check '{self.id}': contains_none needs at least one value")
        if self.type == "mentions_expected" and not self.expected_key:
            raise ValueError(f"check '{self.id}': mentions_expected needs expected_key")
        if self.type == "judge" and not (self.rubric and self.rubric.strip()):
            raise ValueError(f"check '{self.id}': a judge check needs a rubric")
        return self


class GateSpec(Strict):
    """The rules a model must meet to be recommended. Code applies them; no model is consulted."""

    repetitions: int = Field(default=3, ge=1, le=10)
    min_pass_rate: float = Field(default=0.9, ge=0, le=1)
    max_critical_failures: int = Field(default=0, ge=0)
    min_consistency: float = Field(default=0.9, ge=0, le=1)
    max_error_rate: float = Field(default=0.02, ge=0, le=1)
    max_p95_latency_ms: int | None = Field(default=None, ge=1)
    critical_tag: str = "critical"
    judge_min_labels: int = Field(default=10, ge=1)
    judge_min_agreement: float = Field(default=0.8, ge=0, le=1)


class PromptSpec(Strict):
    system: str
    user: str


class TaskSpec(Strict):
    name: str
    description: str = ""
    prompt: PromptSpec
    output_schema: dict[str, Any]
    checks: list[CheckSpec]
    gate: GateSpec = Field(default_factory=GateSpec)
    baseline_model: str | None = None
    # When the provider's content filter blocks a request, most apps send the item to a person.
    # Name the case field that says so, and a block counts as a pass on those cases only.
    blocked_passes_when: Condition | None = None

    @field_validator("output_schema")
    @classmethod
    def _valid_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            Draft202012Validator.check_schema(value)
        except SchemaError as exc:
            raise ValueError(f"output_schema is not a valid JSON Schema: {exc.message}") from exc
        if value.get("type") != "object":
            raise ValueError("output_schema must describe a JSON object")
        return value

    @model_validator(mode="after")
    def _unique_checks(self) -> TaskSpec:
        ids = [c.id for c in self.checks]
        if len(ids) != len(set(ids)):
            raise ValueError("check ids must be unique")
        if not any(c.type == "schema" for c in self.checks):
            raise ValueError("a task needs a schema check: every other check reads the parsed output")
        return self

    @property
    def prompt_hash(self) -> str:
        return canonical_hash({"prompt": self.prompt.model_dump(), "schema": self.output_schema})

    @property
    def task_hash(self) -> str:
        return canonical_hash(self.model_dump(mode="json"))

    def judge_checks(self) -> list[CheckSpec]:
        return [c for c in self.checks if c.type == "judge"]


class Case(Strict):
    id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    input: dict[str, Any]
    expected: dict[str, Any]
    tags: list[str] = Field(default_factory=list)
    notes: str | None = None
    facts: dict[str, Any] | None = None

    def is_critical(self, tag: str) -> bool:
        return tag in self.tags


def dataset_hash(cases: list[Case]) -> str:
    return canonical_hash([c.model_dump(mode="json", exclude={"notes"}) for c in cases])


# ------------------------------------------------------------------------------------------- models


class ProviderSpec(Strict):
    name: str = "Microsoft Foundry"
    endpoint: str
    auth: Literal["entra", "key"] = "entra"
    api_key_env: str = "MODELFIT_FOUNDRY_API_KEY"
    token_scope: str = "https://cognitiveservices.azure.com/.default"
    timeout_seconds: float = Field(default=90, gt=0)
    max_retries: int = Field(default=4, ge=0, le=10)

    @field_validator("endpoint")
    @classmethod
    def _normalise_endpoint(cls, value: str) -> str:
        value = value.strip()
        if not value.startswith(("https://", "http://")):
            raise ValueError("endpoint must be an http(s) URL")
        return value.rstrip("/") + "/"


class ModelSpec(Strict):
    id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    label: str
    deployment: str
    input_per_million: float = Field(ge=0)
    cached_input_per_million: float | None = Field(default=None, ge=0)
    output_per_million: float = Field(ge=0)
    price_source: str | None = None
    concurrency: int = Field(default=4, ge=1, le=64)
    max_output_tokens: int = Field(default=4000, ge=16)
    reasoning_effort: str | None = None
    temperature: float | None = None
    structured_output: Literal["json_schema", "json_object", "none"] = "json_schema"


class JudgeSpec(Strict):
    model: str


class ModelsConfig(Strict):
    provider: ProviderSpec
    prices_checked: str | None = None
    models: list[ModelSpec]
    judge: JudgeSpec | None = None
    budget_usd: float = Field(default=15.0, gt=0)

    @model_validator(mode="after")
    def _consistent(self) -> ModelsConfig:
        ids = [m.id for m in self.models]
        if len(ids) != len(set(ids)):
            raise ValueError("model ids must be unique")
        if self.judge and self.judge.model not in ids:
            raise ValueError(f"judge model '{self.judge.model}' is not in the models list")
        return self

    def get(self, model_id: str) -> ModelSpec:
        for model in self.models:
            if model.id == model_id:
                return model
        raise KeyError(model_id)


# ---------------------------------------------------------------------------------------------- run


class Usage(Strict):
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0


def cost_usd(model: ModelSpec, usage: Usage) -> float:
    """What this call costs at the configured prices. Reasoning tokens are billed as output tokens."""
    cached = min(usage.cached_input_tokens, usage.input_tokens)
    cached_price = model.cached_input_per_million if model.cached_input_per_million is not None else model.input_per_million
    total = (
        (usage.input_tokens - cached) * model.input_per_million
        + cached * cached_price
        + usage.output_tokens * model.output_per_million
    )
    return total / 1_000_000


class CallRecord(Strict):
    """One model call with everything needed to explain or replay it later."""

    kind: Literal["candidate", "judge"]
    model_id: str
    deployment: str
    case_id: str
    rep: int
    request_hash: str
    status: Literal["ok", "error", "skipped", "blocked"]
    error: str | None = None
    http_status: int | None = None
    attempts: int = 0
    latency_ms: float | None = None
    usage: Usage = Field(default_factory=Usage)
    cost_usd: float = 0.0
    cache_hit: bool = False
    finish_reason: str | None = None
    output_text: str | None = None
    started_at: str
    check_id: str | None = None
    target_hash: str | None = None
    target_model_id: str | None = None


class RunManifest(Strict):
    run_id: str
    created_at: str
    finished_at: str | None = None
    status: Literal["running", "complete", "stopped", "budget_reached", "failed"] = "running"
    note: str | None = None
    task: TaskSpec
    cases: list[Case]
    models: list[ModelSpec]
    judge_model: ModelSpec | None = None
    provider_endpoint: str
    repetitions: int
    use_cache: bool
    judge_enabled: bool
    budget_usd: float
    task_hash: str
    prompt_hash: str
    dataset_hash: str
    planned_calls: int
    spend_usd: float = 0.0
