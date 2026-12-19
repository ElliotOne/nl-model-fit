"""Run every case against every chosen model, several times, within a spending limit.

Each call is written to runs/<run_id>/calls.jsonl as soon as it finishes, so an interrupted run
still leaves a complete record of what was asked, what came back and what it cost.
"""

from __future__ import annotations

import asyncio
import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime

from .checks import evaluate_deterministic
from .domain import CallRecord, Case, ModelSpec, RunManifest, TaskSpec, cost_usd, dataset_hash
from .judge import JUDGE_SCHEMA, judge_messages, target_hash
from .prompts import messages_for, missing_inputs, request_body, schema_name
from .provider import ChatProvider, ProviderReply, ReplyCache, request_key
from .workspace import Workspace


class RunError(Exception):
    pass


@dataclass
class RunRequest:
    model_ids: list[str]
    repetitions: int
    use_cache: bool = True
    judge_enabled: bool = True
    budget_usd: float | None = None
    note: str | None = None


@dataclass
class Progress:
    run_id: str = ""
    status: str = "starting"
    total: int = 0
    done: int = 0
    judged: int = 0
    errors: int = 0
    blocked: int = 0
    cache_hits: int = 0
    skipped: int = 0
    spend_usd: float = 0.0
    budget_usd: float = 0.0
    per_model: dict[str, int] = field(default_factory=dict)
    message: str = ""


def new_run_id(now: datetime | None = None) -> str:
    moment = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    return f"{moment}-{secrets.token_hex(2)}"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


class _Budget:
    def __init__(self, limit: float) -> None:
        self.limit = limit
        self.spent = 0.0
        self.reached = False

    def allows(self) -> bool:
        if self.spent >= self.limit:
            self.reached = True
            return False
        return True

    def add(self, amount: float) -> None:
        self.spent += amount


def plan(workspace: Workspace, request: RunRequest) -> tuple[TaskSpec, list[Case], list[ModelSpec], ModelSpec | None, bool, str]:
    task = workspace.load_task()
    cases = workspace.load_cases()
    config = workspace.load_models()
    if not cases:
        raise RunError("there are no cases to run")
    if not request.model_ids:
        raise RunError("choose at least one model")
    try:
        models = [config.get(model_id) for model_id in request.model_ids]
    except KeyError as exc:
        raise RunError(f"unknown model {exc.args[0]}") from exc
    problems = missing_inputs(task, cases)
    if problems:
        raise RunError("some cases are missing prompt inputs: " + "; ".join(problems[:5]))
    judge_model = config.get(config.judge.model) if config.judge else None
    judge_enabled = request.judge_enabled and bool(task.judge_checks()) and judge_model is not None
    return task, cases, models, judge_model, judge_enabled, config.provider.endpoint


async def execute_run(
    workspace: Workspace,
    request: RunRequest,
    provider: ChatProvider,
    *,
    cache: ReplyCache | None = None,
    progress: Progress | None = None,
    stop: asyncio.Event | None = None,
    run_id: str | None = None,
) -> RunManifest:
    task, cases, models, judge_model, judge_enabled, endpoint = plan(workspace, request)
    config = workspace.load_models()
    budget = _Budget(request.budget_usd if request.budget_usd is not None else config.budget_usd)
    progress = progress or Progress()
    stop = stop or asyncio.Event()
    cache = cache if request.use_cache else None

    manifest = RunManifest(
        run_id=run_id or new_run_id(),
        created_at=_now(),
        note=request.note,
        task=task,
        cases=cases,
        models=models,
        judge_model=judge_model if judge_enabled else None,
        provider_endpoint=endpoint,
        repetitions=request.repetitions,
        use_cache=request.use_cache,
        judge_enabled=judge_enabled,
        budget_usd=budget.limit,
        task_hash=task.task_hash,
        prompt_hash=task.prompt_hash,
        dataset_hash=dataset_hash(cases),
        planned_calls=len(models) * len(cases) * request.repetitions,
    )
    workspace.write_manifest(manifest)
    progress.run_id = manifest.run_id
    progress.status = "running"
    progress.total = manifest.planned_calls
    progress.budget_usd = budget.limit
    progress.per_model = {m.id: 0 for m in models}

    semaphores: dict[str, asyncio.Semaphore] = {}
    for model in [*models, *([judge_model] if judge_model else [])]:
        semaphores.setdefault(model.deployment, asyncio.Semaphore(model.concurrency))
    write_lock = asyncio.Lock()
    name = schema_name(task)

    in_flight: dict[str, asyncio.Lock] = {}

    async def call(model: ModelSpec, body: dict, key: str) -> tuple[ProviderReply | None, bool, str | None]:
        if cache is None:
            return await send(model, body, key)
        # Identical requests take turns, and the cache is checked when a turn comes, not when it is queued.
        # Otherwise identical replies queued together would all miss the cache and each be judged again.
        async with in_flight.setdefault(key, asyncio.Lock()):
            if (hit := cache.get(key)) is not None:
                return hit, True, None
            return await send(model, body, key)

    async def send(model: ModelSpec, body: dict, key: str) -> tuple[ProviderReply | None, bool, str | None]:
        if stop.is_set():
            return None, False, "stopped before this call"
        if not budget.allows():
            return None, False, "budget reached before this call"
        async with semaphores[model.deployment]:
            if stop.is_set():
                return None, False, "stopped before this call"
            reply = await provider.complete(body)
        if cache is not None:
            cache.put(key, reply)
        return reply, False, None

    def record(kind: str, model: ModelSpec, case: Case, rep: int, key: str, reply: ProviderReply | None, hit: bool, skip: str | None, **extra) -> CallRecord:
        if reply is None:
            return CallRecord(kind=kind, model_id=model.id, deployment=model.deployment, case_id=case.id, rep=rep,
                              request_hash=key, status="skipped", error=skip, started_at=_now(), **extra)
        cost = cost_usd(model, reply.usage)
        error = reply.error
        status = "blocked" if reply.blocked else ("ok" if reply.status == "ok" else "error")
        if reply.status == "ok" and reply.refusal:
            error = f"refusal: {reply.refusal}"
        return CallRecord(
            kind=kind, model_id=model.id, deployment=model.deployment, case_id=case.id, rep=rep, request_hash=key,
            status=status, error=error, http_status=reply.http_status,
            attempts=reply.attempts, latency_ms=reply.latency_ms, usage=reply.usage, cost_usd=cost, cache_hit=hit,
            finish_reason=reply.finish_reason, output_text=reply.text, started_at=_now(), **extra,
        )

    async def save(rec: CallRecord) -> None:
        async with write_lock:
            workspace.append_call(manifest.run_id, rec)
            if rec.status == "ok" and not rec.cache_hit:
                budget.add(rec.cost_usd)
            progress.spend_usd = budget.spent

    async def judge(model: ModelSpec, case: Case, rep: int, text: str | None) -> None:
        assert judge_model is not None
        parsed, outcomes = evaluate_deterministic(task, case, text)
        pending = {o.check_id for o in outcomes if o.status == "pending"}
        for check in task.judge_checks():
            if check.id not in pending or parsed is None:
                continue
            value = parsed.get(check.field or "")
            body = request_body(judge_model, judge_messages(task, case, check, value), JUDGE_SCHEMA, "judge_verdict")
            key = request_key(endpoint, body, 0)
            reply, hit, skip = await call(judge_model, body, key)
            rec = record("judge", judge_model, case, rep, key, reply, hit, skip, check_id=check.id,
                         target_hash=target_hash(case.id, check.id, value), target_model_id=model.id)
            await save(rec)
            progress.judged += 1

    async def job(model: ModelSpec, case: Case, rep: int) -> None:
        body = request_body(model, messages_for(task, case), task.output_schema, name)
        key = request_key(endpoint, body, rep)
        reply, hit, skip = await call(model, body, key)
        rec = record("candidate", model, case, rep, key, reply, hit, skip)
        await save(rec)
        progress.done += 1
        progress.per_model[model.id] += 1
        progress.cache_hits += int(hit)
        progress.errors += int(rec.status == "error")
        progress.blocked += int(rec.status == "blocked")
        progress.skipped += int(rec.status == "skipped")
        if rec.status == "ok" and judge_enabled:
            await judge(model, case, rep, rec.output_text)

    jobs = [job(model, case, rep) for rep in range(1, request.repetitions + 1) for case in cases for model in models]
    try:
        await asyncio.gather(*jobs)
        if stop.is_set():
            manifest.status = "stopped"
        elif budget.reached:
            manifest.status = "budget_reached"
        else:
            manifest.status = "complete"
    except asyncio.CancelledError:  # Ctrl+C or a server shutdown: record it as stopped
        manifest.status = "stopped"
        raise
    except Exception as exc:  # keep the record of what happened, then report
        manifest.status = "failed"
        manifest.note = f"{manifest.note + ' | ' if manifest.note else ''}failed: {type(exc).__name__}: {exc}"
        raise
    finally:
        manifest.finished_at = _now()
        manifest.spend_usd = round(budget.spent, 6)
        workspace.write_manifest(manifest)
        progress.status = manifest.status
        progress.spend_usd = budget.spent
    return manifest
