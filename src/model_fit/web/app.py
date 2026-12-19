"""The local web UI: FastAPI, server-rendered Jinja2 pages and a little htmx. No build step.

It binds to localhost and refuses cross-site requests, because starting a run spends money.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.base import BaseHTTPMiddleware

from .. import __version__
from ..charts import frontier_svg
from ..domain import ModelsConfig
from ..estimate import estimate_run
from ..evaluation import RunEvaluation, evaluate_run
from ..provider import ChatProvider, FoundryProvider, ProviderConfigError, ReplyCache, make_auth
from ..report import check_gate, decision_markdown, write_gate
from ..runner import Progress, RunError, RunRequest, execute_run, new_run_id, plan
from ..theme import normalise_theme, verdict_word, words
from ..workspace import Workspace, WorkspaceError, parse_csv, parse_jsonl

HERE = Path(__file__).parent
ProviderFactory = Callable[[ModelsConfig], ChatProvider]


def default_provider(config: ModelsConfig) -> ChatProvider:
    return FoundryProvider(config.provider, make_auth(config.provider, os.environ))


@dataclass
class ActiveRun:
    progress: Progress
    stop: asyncio.Event
    task: asyncio.Task | None = None
    error: str | None = None


class RunManager:
    """One run at a time: parallel runs would only compete for the same rate limits."""

    def __init__(self, workspace: Workspace, provider_factory: ProviderFactory) -> None:
        self.workspace = workspace
        self.provider_factory = provider_factory
        self.runs: dict[str, ActiveRun] = {}

    def active(self) -> str | None:
        for run_id, run in self.runs.items():
            if run.task is not None and not run.task.done():
                return run_id
        return None

    def start(self, request: RunRequest) -> str:
        if self.active():
            raise RunError("a run is already in progress")
        plan(self.workspace, request)  # fail on the form, before any task starts, if the run cannot work
        config = self.workspace.load_models()
        run_id = new_run_id()
        active = ActiveRun(progress=Progress(run_id=run_id), stop=asyncio.Event())
        provider = self.provider_factory(config)
        cache = ReplyCache(self.workspace.cache_dir)

        async def go() -> None:
            try:
                await execute_run(self.workspace, request, provider, cache=cache, progress=active.progress, stop=active.stop, run_id=run_id)
            except Exception as exc:  # recorded in the manifest too; shown on the progress page
                active.error = f"{type(exc).__name__}: {exc}"
                active.progress.status = "failed"
            finally:
                close = getattr(provider, "aclose", None)
                if close is not None:
                    await close()

        active.task = asyncio.create_task(go())
        self.runs[run_id] = active
        return run_id


class LocalOnlyMiddleware(BaseHTTPMiddleware):
    """Block DNS rebinding (unknown Host) and cross-site form posts (foreign Origin)."""

    def __init__(self, app: Any, allowed_hosts: set[str]) -> None:
        super().__init__(app)
        self.allowed_hosts = allowed_hosts

    async def dispatch(self, request: Request, call_next):  # type: ignore[override]
        host = (request.headers.get("host") or "").rsplit(":", 1)[0].strip("[]").lower()
        if host not in self.allowed_hosts:
            return PlainTextResponse("Model Fit only answers on localhost.", status_code=403)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            fetch_site = request.headers.get("sec-fetch-site")
            if origin and urlparse(origin).hostname not in self.allowed_hosts:
                return PlainTextResponse("Cross-site request refused.", status_code=403)
            if fetch_site and fetch_site not in ("same-origin", "none"):
                return PlainTextResponse("Cross-site request refused.", status_code=403)
        return await call_next(request)


def _money(value: float | None) -> str:
    if value is None:
        return "n/a"
    if 0 < value < 0.01:
        return f"${value:.4f}"
    return f"${value:,.2f}"


def _price(value: float) -> str:
    """A list price, with every digit that matters: $0.075, not $0.07."""
    text = f"{value:,.4f}".rstrip("0")
    whole, _, decimals = text.partition(".")
    return f"${whole}.{decimals.ljust(2, '0')}"


# Check types in the words the results and the README use.
CHECK_TYPES = {
    "schema": "Matches the format",
    "equals": "Exact match",
    "number_close": "Number within a tolerance",
    "contains_none": "Phrases that must not appear",
    "mentions_expected": "Values that must be mentioned",
}


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _secs(ms: float | None) -> str:
    return "n/a" if ms is None else f"{ms / 1000:.1f}s"


def _pretty(text: str | None) -> str:
    if not text:
        return ""
    try:
        return json.dumps(json.loads(text), indent=2, ensure_ascii=False)
    except (json.JSONDecodeError, TypeError):
        return text


def _input_view(value: Any) -> dict[str, str]:
    """How to show one case input in full: short text inline, JSON pretty-printed, longer text with its line breaks."""
    if not isinstance(value, str):
        return {"kind": "block", "text": json.dumps(value, indent=2, ensure_ascii=False)}
    stripped = value.strip()
    if stripped[:1] in ("[", "{"):
        try:
            return {"kind": "block", "text": json.dumps(json.loads(stripped), indent=2, ensure_ascii=False)}
        except json.JSONDecodeError:
            pass
    if "\n" in stripped or len(stripped) > 80:
        return {"kind": "text", "text": stripped}
    return {"kind": "short", "text": stripped}


def create_app(workspace: Workspace, provider_factory: ProviderFactory | None = None, allowed_hosts: set[str] | None = None) -> FastAPI:
    app = FastAPI(title="Model Fit", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(LocalOnlyMiddleware, allowed_hosts=allowed_hosts or {"127.0.0.1", "localhost", "::1", "testserver"})
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    # The stylesheet URL changes when the file does, so a browser never keeps an old copy after an update.
    templates.env.globals["css_version"] = hashlib.sha256((HERE / "static" / "app.css").read_bytes()).hexdigest()[:12]
    templates.env.globals["check_types"] = CHECK_TYPES
    templates.env.filters.update(money=_money, price=_price, pct=_pct, secs=_secs, pretty=_pretty, input_view=_input_view)
    manager = RunManager(workspace, provider_factory or default_provider)
    app.state.manager = manager
    app.state.workspace = workspace

    def page(request: Request, name: str, status_code: int = 200, **context: Any) -> HTMLResponse:
        theme = normalise_theme(request.cookies.get("modelfit_theme"))
        if "ev" in context:
            labels_by_id = {c.id: c.label for c in context["ev"].manifest.task.checks}
            context["check_labels"] = {**labels_by_id, "content_filter": "Content filter"}
        context.update(
            request=request,
            theme=theme,
            w=words(theme),
            vw=lambda verdict: verdict_word(theme, verdict),
            workspace_name=workspace.root.name,
            active_run=manager.active(),
            version=__version__,
        )
        return templates.TemplateResponse(request, name, context, status_code=status_code)

    def load_eval(run_id: str) -> RunEvaluation:
        try:
            run = workspace.load_run(run_id)
        except WorkspaceError as exc:
            raise HTTPException(404, str(exc)) from exc
        return evaluate_run(run, workspace.load_labels())

    def safe_back(request: Request) -> str:
        ref = request.headers.get("referer")
        if ref:
            parsed = urlparse(ref)
            if parsed.path.startswith("/") and not parsed.path.startswith("//"):
                return parsed.path + (f"?{parsed.query}" if parsed.query else "")
        return "/"

    # -- overview ---------------------------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    async def overview(request: Request):
        problems: list[str] = []
        task = cases = config = None
        try:
            task = workspace.load_task()
        except WorkspaceError as exc:
            problems.append(str(exc))
        try:
            cases = workspace.load_cases()
        except WorkspaceError as exc:
            problems.append(str(exc))
        try:
            config = workspace.load_models()
        except WorkspaceError as exc:
            problems.append(str(exc))
        runs = workspace.list_runs()
        latest = load_eval(runs[0].run_id) if runs else None
        gate = check_gate(workspace) if task and cases is not None else None
        critical = sum(1 for c in cases or [] if task and c.is_critical(task.gate.critical_tag))
        return page(request, "overview.html", task=task, cases=cases or [], config=config, runs=runs,
                    latest=latest, problems=problems, gate=gate, critical=critical, gate_saved=workspace.gate_path.exists())

    @app.post("/theme")
    async def toggle_theme(request: Request):
        current = normalise_theme(request.cookies.get("modelfit_theme"))
        response = RedirectResponse(safe_back(request), status_code=303)
        response.set_cookie("modelfit_theme", "plain" if current == "christmas" else "christmas",
                            max_age=60 * 60 * 24 * 365, samesite="strict", httponly=True)
        return response

    # -- task -------------------------------------------------------------------------------------

    @app.get("/task", response_class=HTMLResponse)
    async def task_page(request: Request):
        task = workspace.load_task()
        raw = workspace.task_path.read_text(encoding="utf-8")
        return page(request, "task.html", task=task, raw=raw, error=None, saved=request.query_params.get("saved"))

    @app.post("/task", response_class=HTMLResponse)
    async def task_save(request: Request, body: str = Form(...)):
        from pydantic import ValidationError

        from ..domain import TaskSpec

        try:
            task = TaskSpec.model_validate_json(body)
        except ValidationError as exc:
            errors = "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'task'}: {e['msg']}" for e in exc.errors()[:6])
            return page(request, "task.html", status_code=422, task=workspace.load_task(), raw=body, error=errors, saved=None)
        workspace.save_task(task)
        return RedirectResponse("/task?saved=1", status_code=303)

    # -- cases ------------------------------------------------------------------------------------

    @app.get("/cases", response_class=HTMLResponse)
    async def cases_page(request: Request, tag: str | None = None):
        cases = workspace.load_cases()
        task = workspace.load_task()
        tags = sorted({t for c in cases for t in c.tags})
        shown = [c for c in cases if not tag or tag in c.tags]
        return page(request, "cases.html", cases=shown, total=len(cases), tags=tags, tag=tag, task=task,
                    message=request.query_params.get("message"), errors=[])

    @app.post("/cases/import", response_class=HTMLResponse)
    async def cases_import(request: Request, file: UploadFile, mode: str = Form("append")):
        text = (await file.read()).decode("utf-8-sig", errors="replace")
        name = (file.filename or "").lower()
        report = parse_csv(text) if name.endswith(".csv") else parse_jsonl(text)
        task = workspace.load_task()
        cases = workspace.load_cases()
        tags = sorted({t for c in cases for t in c.tags})
        if not report.ok or not report.cases:
            errors = report.errors or ["the file has no cases"]
            return page(request, "cases.html", status_code=422, cases=cases, total=len(cases), tags=tags, tag=None,
                        task=task, message=None, errors=errors)
        try:
            merged = workspace.import_cases(report, "replace" if mode == "replace" else "append")
        except WorkspaceError as exc:
            return page(request, "cases.html", status_code=422, cases=cases, total=len(cases), tags=tags, tag=None,
                        task=task, message=None, errors=[str(exc)])
        return RedirectResponse(f"/cases?message=Imported {len(report.cases)} cases. The workspace now has {len(merged)}.", status_code=303)

    # -- models -----------------------------------------------------------------------------------

    @app.get("/models", response_class=HTMLResponse)
    async def models_page(request: Request):
        config = workspace.load_models()
        raw = workspace.models_path.read_text(encoding="utf-8")
        overridden = bool(os.environ.get("MODELFIT_FOUNDRY_ENDPOINT"))
        return page(request, "models.html", config=config, raw=raw, error=None, overridden=overridden,
                    saved=request.query_params.get("saved"))

    @app.post("/models", response_class=HTMLResponse)
    async def models_save(request: Request, body: str = Form(...)):
        try:
            workspace.save_models_text(body)
        except (WorkspaceError, json.JSONDecodeError) as exc:
            return page(request, "models.html", status_code=422, config=workspace.load_models(), raw=body, error=str(exc),
                        overridden=bool(os.environ.get("MODELFIT_FOUNDRY_ENDPOINT")), saved=None)
        return RedirectResponse("/models?saved=1", status_code=303)

    @app.post("/models/{model_id}/ping", response_class=HTMLResponse)
    async def model_ping(request: Request, model_id: str):
        config = workspace.load_models()
        try:
            model = config.get(model_id)
        except KeyError as exc:
            raise HTTPException(404, "unknown model") from exc
        quick = config.model_copy(update={"provider": config.provider.model_copy(update={"max_retries": 1})})
        try:
            provider = (provider_factory or default_provider)(quick)
        except Exception as exc:
            return page(request, "partials/ping.html", ok=False, detail=f"{type(exc).__name__}: {exc}")
        body: dict[str, Any] = {"model": model.deployment, "messages": [{"role": "user", "content": "Reply with the word ready."}],
                                "max_completion_tokens": 256}
        if model.reasoning_effort:
            body["reasoning_effort"] = model.reasoning_effort
        try:
            reply = await provider.complete(body)
        finally:
            close = getattr(provider, "aclose", None)
            if close is not None:
                await close()
        if reply.status == "ok":
            return page(request, "partials/ping.html", ok=True, detail=f"answered in {_secs(reply.latency_ms)}")
        return page(request, "partials/ping.html", ok=False, detail=reply.error or "failed")

    # -- runs -------------------------------------------------------------------------------------

    def run_request_from(form: dict[str, Any], config: ModelsConfig) -> RunRequest:
        model_ids = [m.id for m in config.models if form.get(f"model_{m.id}")]
        try:
            reps = max(1, min(10, int(form.get("repetitions") or 1)))
        except ValueError:
            reps = 1
        try:
            budget = float(form["budget"]) if form.get("budget") else None
        except ValueError:
            budget = None
        return RunRequest(
            model_ids=model_ids,
            repetitions=reps,
            use_cache=bool(form.get("use_cache")),
            judge_enabled=bool(form.get("judge_enabled")),
            budget_usd=budget,
            note=(form.get("note") or "").strip()[:200] or None,
        )

    @app.get("/runs", response_class=HTMLResponse)
    async def runs_page(request: Request):
        rows = []
        for manifest in workspace.list_runs():
            ev = load_eval(manifest.run_id)
            rows.append((manifest, ev.recommendation))
        return page(request, "runs.html", rows=rows)

    @app.get("/runs/new", response_class=HTMLResponse)
    async def new_run(request: Request):
        task = workspace.load_task()
        config = workspace.load_models()
        cases = workspace.load_cases()
        return page(request, "run_new.html", task=task, config=config, cases=cases, error=request.query_params.get("error"))

    @app.post("/runs/estimate", response_class=HTMLResponse)
    async def run_estimate(request: Request):
        form = dict(await request.form())
        config = workspace.load_models()
        req = run_request_from(form, config)
        try:
            estimate = estimate_run(workspace, req)
        except (RunError, WorkspaceError) as exc:
            return page(request, "partials/estimate.html", estimate=None, error=str(exc))
        return page(request, "partials/estimate.html", estimate=estimate, error=None)

    @app.post("/runs")
    async def start_run(request: Request):
        form = dict(await request.form())
        config = workspace.load_models()
        req = run_request_from(form, config)
        try:
            run_id = manager.start(req)
        except (RunError, WorkspaceError, ProviderConfigError) as exc:
            return RedirectResponse(f"/runs/new?error={quote(str(exc))}", status_code=303)
        return RedirectResponse(f"/runs/{run_id}/live", status_code=303)

    @app.get("/runs/{run_id}/live", response_class=HTMLResponse)
    async def run_live(request: Request, run_id: str):
        active = manager.runs.get(run_id)
        if active is None:
            return RedirectResponse(f"/runs/{run_id}", status_code=303)
        return page(request, "run_live.html", run_id=run_id, p=active.progress, error=active.error)

    @app.get("/runs/{run_id}/progress", response_class=HTMLResponse)
    async def run_progress(request: Request, run_id: str):
        active = manager.runs.get(run_id)
        if active is None or (active.task is not None and active.task.done() and active.error is None):
            return Response(content="", headers={"HX-Redirect": f"/runs/{run_id}"})
        return page(request, "partials/progress.html", run_id=run_id, p=active.progress, error=active.error)

    @app.post("/runs/{run_id}/stop")
    async def run_stop(run_id: str):
        active = manager.runs.get(run_id)
        if active is not None:
            active.stop.set()
            active.progress.message = "Stopping: calls already sent will finish and be recorded."
        return Response(status_code=204)

    @app.get("/runs/{run_id}", response_class=HTMLResponse)
    async def run_results(request: Request, run_id: str, show: str = "all"):
        ev = load_eval(run_id)
        theme = normalise_theme(request.cookies.get("modelfit_theme"))
        chart = frontier_svg(ev.summaries, min_pass_rate=ev.manifest.task.gate.min_pass_rate,
                             recommended_id=ev.recommendation.model_id, words=words(theme))
        rows = []
        for case in ev.manifest.cases:
            cells = [ev.cells.get((m.id, case.id)) for m in ev.manifest.models]
            verdicts = {c.verdict for c in cells if c}
            critical = case.is_critical(ev.manifest.task.gate.critical_tag)
            if show == "split" and len(verdicts) < 2:
                continue
            if show == "critical" and not critical:
                continue
            if show == "trouble" and verdicts <= {"nice"}:
                continue
            rows.append((case, cells, critical))
        cards = sorted(ev.summaries, key=lambda s: s.cost_per_case if s.cost_per_case is not None else float("inf"))
        return page(request, "results.html", ev=ev, chart=chart, rows=rows, show=show, run_id=run_id, cards=cards)

    @app.get("/runs/{run_id}/cases/{case_id}", response_class=HTMLResponse)
    async def case_detail(request: Request, run_id: str, case_id: str):
        ev = load_eval(run_id)
        case = next((c for c in ev.manifest.cases if c.id == case_id), None)
        if case is None:
            raise HTTPException(404, "case not found")
        ids = [c.id for c in ev.manifest.cases]
        index = ids.index(case_id)
        cells = [(m, ev.cells.get((m.id, case_id))) for m in ev.manifest.models]
        labels = workspace.load_labels()
        return page(request, "case.html", ev=ev, case=case, cells=cells, labels=labels, run_id=run_id,
                    prev_id=ids[index - 1] if index > 0 else None, next_id=ids[index + 1] if index + 1 < len(ids) else None,
                    judge_checks=ev.manifest.task.judge_checks())

    @app.post("/labels", response_class=HTMLResponse)
    async def save_label(request: Request, target: str = Form(...), check_id: str = Form(...), case_id: str = Form(...),
                         model_id: str = Form(...), verdict: str = Form(...), judge_verdict: str = Form(""),
                         judge_reason: str = Form("")):
        value = verdict if verdict in ("nice", "naughty") else None
        workspace.save_label(target_hash=target, check_id=check_id, case_id=case_id, model_id=model_id, verdict=value)
        return page(request, "partials/label.html", target=target, check_id=check_id, case_id=case_id, model_id=model_id,
                    current=value, judge_verdict=judge_verdict or None, judge_reason=judge_reason or None)

    @app.get("/runs/{run_id}/judge", response_class=HTMLResponse)
    async def judge_page(request: Request, run_id: str, filter: str = "unlabelled"):
        ev = load_eval(run_id)
        labels = workspace.load_labels()
        queue: dict[str, list[dict[str, Any]]] = {}
        for check in ev.manifest.task.judge_checks():
            seen: set[str] = set()
            items: list[dict[str, Any]] = []
            for case in ev.manifest.cases:
                for model in ev.manifest.models:
                    cell = ev.cells.get((model.id, case.id))
                    if not cell:
                        continue
                    for rep in cell.reps:
                        judged = rep.judged.get(check.id)
                        if judged is None or judged.target_hash in seen or rep.parsed is None:
                            continue
                        seen.add(judged.target_hash)
                        label = labels.get(judged.target_hash)
                        if filter == "unlabelled" and label is not None:
                            continue
                        if filter == "labelled" and label is None:
                            continue
                        if filter == "disagree" and (label is None or label.verdict == judged.verdict):
                            continue
                        # The same correct decision the judge was given: everything expected except the field being graded.
                        decision = {k: v for k, v in case.expected.items() if k != check.field}
                        items.append({"case": case, "model": model, "value": rep.parsed.get(check.field or ""),
                                      "decision": decision, "judge": judged, "label": label, "target": judged.target_hash})
            # Interleave models so a short labelling session still covers each of them, and within a model
            # take answers in hash order: stable between visits, but spread across cases rather than file order,
            # so the first ten labels are not ten copies of the easiest case.
            by_model: dict[str, list[dict[str, Any]]] = {}
            for it in sorted(items, key=lambda it: it["target"]):
                by_model.setdefault(it["model"].id, []).append(it)
            mixed: list[dict[str, Any]] = []
            while any(by_model.values()):
                for key in list(by_model):
                    if by_model[key]:
                        mixed.append(by_model[key].pop(0))
            queue[check.id] = mixed[:60]
        return page(request, "judge.html", ev=ev, queue=queue, run_id=run_id, filter=filter,
                    system_prompt=ev.manifest.task.prompt.system)

    @app.get("/runs/{run_id}/export", response_class=HTMLResponse)
    async def export_page(request: Request, run_id: str):
        ev = load_eval(run_id)
        markdown = decision_markdown(ev, workspace)
        gate = check_gate(workspace)
        gate_run = None
        if workspace.gate_path.exists():
            try:
                gate_run = json.loads(workspace.gate_path.read_text(encoding="utf-8")).get("source_run")
            except json.JSONDecodeError:
                gate_run = None
        return page(request, "export.html", ev=ev, markdown=markdown, run_id=run_id, gate=gate, gate_run=gate_run, gate_saved=workspace.gate_path.exists(),
                    saved=request.query_params.get("saved"))

    @app.get("/runs/{run_id}/decision.md")
    async def decision_download(run_id: str):
        ev = load_eval(run_id)
        return PlainTextResponse(decision_markdown(ev, workspace), media_type="text/markdown; charset=utf-8",
                                 headers={"Content-Disposition": f'attachment; filename="model-decision-{run_id}.md"'})

    @app.get("/runs/{run_id}/calls.jsonl")
    async def calls_download(run_id: str):
        path = workspace.run_dir(run_id) / "calls.jsonl"
        if not path.exists():
            raise HTTPException(404, "no calls recorded")
        return PlainTextResponse(path.read_text(encoding="utf-8"), media_type="application/x-ndjson",
                                 headers={"Content-Disposition": f'attachment; filename="calls-{run_id}.jsonl"'})

    @app.post("/runs/{run_id}/gate")
    async def save_gate(run_id: str):
        ev = load_eval(run_id)
        write_gate(workspace, ev)
        return RedirectResponse(f"/runs/{run_id}/export?saved=1", status_code=303)

    return app
