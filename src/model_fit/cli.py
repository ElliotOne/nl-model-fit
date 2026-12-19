"""Command line: serve the UI, run from a terminal or CI, print the decision, check the gate."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from .domain import ModelsConfig
from .evaluation import evaluate_run
from .provider import FoundryProvider, ProviderConfigError, ReplyCache, make_auth
from .report import check_gate, decision_markdown, write_gate
from .runner import Progress, RunError, RunRequest, execute_run
from .workspace import Workspace, WorkspaceError


def _workspace(path: str) -> Workspace:
    return Workspace(Path(path))


def _provider(config: ModelsConfig) -> FoundryProvider:
    return FoundryProvider(config.provider, make_auth(config.provider, os.environ))


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .web.app import create_app

    workspace = _workspace(args.workspace)
    hosts = {"127.0.0.1", "localhost", "::1"}
    if args.host not in hosts:
        print(f"Refusing to bind to {args.host}: Model Fit spends money on every run, so it only listens on localhost.", file=sys.stderr)
        return 2
    print(f"Model Fit on http://{args.host}:{args.port}  (workspace: {workspace.root})")
    uvicorn.run(create_app(workspace), host=args.host, port=args.port, log_level="warning")
    return 0


async def _run(args: argparse.Namespace) -> int:
    workspace = _workspace(args.workspace)
    config = workspace.load_models()
    model_ids = [m.strip() for m in args.models.split(",")] if args.models else [m.id for m in config.models]
    task = workspace.load_task()
    request = RunRequest(
        model_ids=model_ids,
        repetitions=args.reps or task.gate.repetitions,
        use_cache=not args.no_cache,
        judge_enabled=not args.no_judge,
        budget_usd=args.budget,
        note=args.note,
    )
    provider = _provider(config)
    progress = Progress()
    stop = asyncio.Event()

    async def report_progress() -> None:
        last = -1
        while True:
            await asyncio.sleep(2)
            if progress.done != last:
                last = progress.done
                print(f"  {progress.done}/{progress.total} calls | judged {progress.judged} | errors {progress.errors} | "
                      f"blocked {progress.blocked} | cached {progress.cache_hits} | ${progress.spend_usd:.4f}", flush=True)

    reporter = asyncio.create_task(report_progress())
    try:
        manifest = await execute_run(workspace, request, provider, cache=ReplyCache(workspace.cache_dir), progress=progress, stop=stop)
    finally:
        reporter.cancel()
        await provider.aclose()

    ev = evaluate_run(workspace.load_run(manifest.run_id), workspace.load_labels())
    print(f"\nRun {manifest.run_id}: {manifest.status}, spent ${manifest.spend_usd:.4f}\n")
    width = max(len(s.label) for s in ev.summaries)
    print(f"  {'Model'.ljust(width)}  nice  naughty  twice  error  pass   cost/1k   gate")
    for s in sorted(ev.summaries, key=lambda s: s.cost_per_case if s.cost_per_case is not None else float("inf")):
        cost = f"${s.cost_per_1k:.2f}" if s.cost_per_1k is not None else "n/a"
        print(f"  {s.label.ljust(width)}  {s.nice:>4}  {s.naughty:>7}  {s.checked_twice:>5}  {s.error_cases:>5}  "
              f"{s.pass_rate:>4.0%}  {cost:>8}   {'pass' if s.on_nice_list else 'fail'}")
        for rule in s.failed_rules:
            print(f"  {' ' * width}    {rule.rule}: {rule.detail}")
    rec = ev.recommendation
    print(f"\n{'Recommended: ' + rec.headline if rec.model_id else rec.headline}. {rec.detail}")
    for cal in ev.calibrations.values():
        print(f"Judge on {cal.check_id}: {cal.reason}")
    if args.write_gate:
        write_gate(workspace, ev)
        print(f"Wrote {workspace.gate_path}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    workspace = _workspace(args.workspace)
    runs = workspace.list_runs()
    if not runs:
        print("No runs in this workspace yet.", file=sys.stderr)
        return 1
    run_id = args.run or runs[0].run_id
    ev = evaluate_run(workspace.load_run(run_id), workspace.load_labels())
    text = decision_markdown(ev, workspace)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(text)
    if args.write_gate:
        write_gate(workspace, ev)
        print(f"Wrote {workspace.gate_path}", file=sys.stderr)
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    result = check_gate(_workspace(args.workspace), args.deployment)
    for message in result.messages:
        print(message)
    return result.exit_code


async def _ping(args: argparse.Namespace) -> int:
    workspace = _workspace(args.workspace)
    config = workspace.load_models()
    quick = config.model_copy(update={"provider": config.provider.model_copy(update={"max_retries": 1})})
    provider = _provider(quick)
    wanted = [m.strip() for m in args.models.split(",")] if args.models else [m.id for m in config.models]
    failures = 0
    try:
        for model_id in wanted:
            model = config.get(model_id)
            body = {"model": model.deployment, "messages": [{"role": "user", "content": "Reply with the word ready."}], "max_completion_tokens": 256}
            if model.reasoning_effort:
                body["reasoning_effort"] = model.reasoning_effort
            reply = await provider.complete(body)
            if reply.status == "ok":
                print(f"  ready   {model.label} ({model.deployment}), {reply.latency_ms / 1000:.1f}s")
            else:
                failures += 1
                print(f"  failed  {model.label} ({model.deployment}): {reply.error}")
    finally:
        await provider.aclose()
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="model-fit", description="Find the cheapest model that is good enough for your task.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("serve", help="open the web UI for a workspace")
    p.add_argument("workspace")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8040)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("run", help="run the cases against the models from the terminal")
    p.add_argument("workspace")
    p.add_argument("--models", help="comma-separated model ids (default: all)")
    p.add_argument("--reps", type=int, help="repetitions per case (default: the task's gate setting)")
    p.add_argument("--budget", type=float, help="spending limit in USD for this run")
    p.add_argument("--no-cache", action="store_true", help="ignore cached replies")
    p.add_argument("--no-judge", action="store_true", help="skip the AI judge")
    p.add_argument("--note", help="a note stored with the run")
    p.add_argument("--write-gate", action="store_true", help="save modelfit.gate.json from this run")
    p.set_defaults(func=lambda a: asyncio.run(_run(a)))

    p = sub.add_parser("report", help="print the decision record for a run")
    p.add_argument("workspace")
    p.add_argument("--run", help="run id (default: the latest)")
    p.add_argument("--out", help="write the Markdown to this file")
    p.add_argument("--write-gate", action="store_true", help="save modelfit.gate.json from this run")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("check", help="CI gate: exit 0 approved, 1 not approved, 2 stale")
    p.add_argument("workspace")
    p.add_argument("--deployment", help="fail unless this is the approved deployment")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("ping", help="check that each deployment answers")
    p.add_argument("workspace")
    p.add_argument("--models", help="comma-separated model ids (default: all)")
    p.set_defaults(func=lambda a: asyncio.run(_ping(a)))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except (WorkspaceError, RunError, ProviderConfigError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyError as exc:
        print(f"error: unknown model {exc.args[0]}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Calls already made are recorded in the run folder.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
