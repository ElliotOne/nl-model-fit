"""What a run will cost before you start it.

When an earlier run used the same prompt, the estimate is the average real cost per call from that
run. Otherwise it is a rough guess from the prompt length. Replies already in the cache are free.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .domain import Usage, cost_usd
from .prompts import messages_for, request_body, schema_name
from .provider import ReplyCache, request_key
from .runner import RunRequest, plan
from .workspace import Workspace

ROUGH_OUTPUT_TOKENS = 400  # a short JSON object plus some reasoning
ROUGH_JUDGE_OUTPUT_TOKENS = 150


@dataclass
class ModelEstimate:
    model_id: str
    label: str
    calls: int
    cached: int
    cost_per_call: float
    cost: float
    basis: str


@dataclass
class RunEstimate:
    models: list[ModelEstimate]
    judge_calls: int
    judge_cost: float
    judge_basis: str
    total: float
    budget: float

    @property
    def calls(self) -> int:
        return sum(m.calls for m in self.models)

    @property
    def over_budget(self) -> bool:
        return self.total > self.budget


def _history(workspace: Workspace, prompt_hash: str) -> dict[str, list[float]]:
    """Real cost per call, by model id, from earlier runs of the same prompt."""
    costs: dict[str, list[float]] = {}
    for manifest in workspace.list_runs()[:10]:
        if manifest.prompt_hash != prompt_hash:
            continue
        for call in workspace.load_run(manifest.run_id).calls:
            if call.status == "ok":
                key = f"{call.kind}:{call.model_id}"
                costs.setdefault(key, []).append(call.cost_usd)
    return costs


def estimate_run(workspace: Workspace, request: RunRequest) -> RunEstimate:
    task, cases, models, judge_model, judge_enabled, endpoint = plan(workspace, request)
    config = workspace.load_models()
    history = _history(workspace, task.prompt_hash)
    cache = ReplyCache(workspace.cache_dir) if request.use_cache else None
    name = schema_name(task)

    estimates: list[ModelEstimate] = []
    for model in models:
        bodies = [request_body(model, messages_for(task, case), task.output_schema, name) for case in cases]
        cached = 0
        if cache is not None:
            for body in bodies:
                for rep in range(1, request.repetitions + 1):
                    cached += cache.get(request_key(endpoint, body, rep)) is not None
        past = history.get(f"candidate:{model.id}")
        if past:
            per_call = sum(past) / len(past)
            basis = f"average of {len(past)} earlier calls"
        else:
            chars = sum(len(json.dumps(b["messages"])) + len(json.dumps(task.output_schema)) for b in bodies) / len(bodies)
            per_call = cost_usd(model, Usage(input_tokens=int(chars / 4), output_tokens=ROUGH_OUTPUT_TOKENS))
            basis = "rough guess from the prompt length"
        calls = len(cases) * request.repetitions
        estimates.append(ModelEstimate(model.id, model.label, calls, cached, per_call, per_call * (calls - cached), basis))

    judge_calls, judge_cost, judge_basis = 0, 0.0, "the judge is off"
    if judge_enabled and judge_model is not None:
        judge_calls = sum(e.calls for e in estimates) * len(task.judge_checks())
        past = history.get(f"judge:{judge_model.id}")
        if past:
            per_call = sum(past) / len(past)
            judge_basis = f"{judge_model.label}, average of {len(past)} earlier calls"
        else:
            prompt_chars = len(task.prompt.user) + 1500
            per_call = cost_usd(judge_model, Usage(input_tokens=prompt_chars // 4, output_tokens=ROUGH_JUDGE_OUTPUT_TOKENS))
            judge_basis = f"{judge_model.label}, rough guess"
        judge_cost = per_call * judge_calls

    total = sum(e.cost for e in estimates) + judge_cost
    budget = request.budget_usd if request.budget_usd is not None else config.budget_usd
    return RunEstimate(estimates, judge_calls, judge_cost, judge_basis, total, budget)
