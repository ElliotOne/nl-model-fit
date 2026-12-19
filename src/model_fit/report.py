"""The two things a run leaves behind for other people: a decision record and a gate file.

The decision record is for reviewers. The gate file is for CI: it pins the approved model to the
exact task, prompt and dataset it was tested on, so a later change to any of them fails the build
until someone runs Model Fit again.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from .domain import canonical_hash, dataset_hash
from .evaluation import RunEvaluation
from .workspace import Label, Workspace, WorkspaceError

GATE_VERSION = 1


def _money(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if value < 0.01 and value > 0:
        return f"${value:.4f}"
    return f"${value:,.{digits}f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _seconds(ms: float | None) -> str:
    return "n/a" if ms is None else f"{ms / 1000:.1f}s"


def labels_hash(labels: dict[str, Label]) -> str:
    return canonical_hash(sorted((h, lb.verdict) for h, lb in labels.items()))


def decision_markdown(ev: RunEvaluation, workspace: Workspace | None = None) -> str:
    m = ev.manifest
    rec = ev.recommendation
    prices_checked = None
    if workspace is not None:
        try:
            prices_checked = workspace.load_models().prices_checked
        except WorkspaceError:
            prices_checked = None
    lines: list[str] = [f"# Model decision: {m.task.name}", ""]

    if rec.model_id:
        chosen = ev.model(rec.model_id)
        lines += [
            "## Decision",
            "",
            f"Use **{chosen.label}** (deployment `{chosen.deployment}`) for this task.",
            "",
            rec.detail,
        ]
        if rec.savings_vs_baseline is not None and rec.baseline_model_id:
            baseline = ev.model(rec.baseline_model_id)
            lines += ["", f"That is {rec.savings_vs_baseline:.0%} cheaper per case than the baseline, {baseline.label}."]
        lines += [""]
    else:
        lines += ["## Decision", "", f"**{rec.headline}.** {rec.detail}", ""]

    lines += [
        "## Evidence",
        "",
        f"Run `{m.run_id}` on {m.created_at[:10]}: {len(m.cases)} cases, {m.repetitions} "
        f"repetition{'s' if m.repetitions != 1 else ''} each, {len(m.models)} model{'s' if len(m.models) != 1 else ''}. Status: {m.status}.",
        "",
        "| Model | Nice | Naughty | Checked twice | Errors | Pass rate | Consistency | Critical not Nice | p95 latency | Cost per 1k cases | Nice List |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for s in sorted(ev.summaries, key=lambda s: s.cost_per_case if s.cost_per_case is not None else float("inf")):
        lines.append(
            f"| {s.label} | {s.nice} | {s.naughty} | {s.checked_twice} | {s.error_cases} | {_pct(s.pass_rate)} | "
            f"{_pct(s.consistency)} | {len(s.critical_failures)} | {_seconds(s.p95_ms)} | {_money(s.cost_per_1k)} | "
            f"{'yes' if s.on_nice_list else 'no'} |"
        )
    lines += [""]

    failed = [s for s in ev.summaries if not s.on_nice_list]
    if failed:
        lines += ["### Why the others are not on the Nice List", ""]
        for s in failed:
            for rule in s.failed_rules:
                lines.append(f"- **{s.label}**, {rule.rule.lower()}: {rule.detail}")
        lines += [""]

    blocked = sum(s.blocked_calls for s in ev.summaries)
    if blocked:
        cond = m.task.blocked_passes_when
        rule = (f"A block counts as a pass only on cases that expect `{cond.expected}` = `{json.dumps(cond.equals)}`."
                if cond else "The task does not accept blocks, so each one counts as a failed repetition.")
        lines += [f"The provider's content filter blocked {blocked} call{'s' if blocked != 1 else ''}. {rule}", ""]

    gate = m.task.gate
    lines += [
        "### Rules applied",
        "",
        f"- Nice on at least {gate.min_pass_rate:.0%} of cases (every repetition must pass).",
        f"- At most {gate.max_critical_failures} critical case{'s' if gate.max_critical_failures != 1 else ''} not Nice "
        f"(cases tagged `{gate.critical_tag}`).",
        f"- The same result on every repetition for at least {gate.min_consistency:.0%} of cases.",
        f"- At most {gate.max_error_rate:.0%} of calls failing after retries.",
    ]
    if gate.max_p95_latency_ms:
        lines.append(f"- 95% of calls answered within {gate.max_p95_latency_ms / 1000:.1f}s.")
    lines += ["- Every planned call made.", ""]

    if ev.calibrations:
        lines += ["### The AI judge", ""]
        judge_label = m.judge_model.label if m.judge_model else "not run"
        for cal in ev.calibrations.values():
            kappa = f" Cohen's kappa: {cal.kappa:.2f}." if cal.kappa is not None else ""
            lines.append(f"- `{cal.check_id}` judged by {judge_label}: {cal.reason}{kappa}")
        lines += [""]

    lines += [
        "## Cost",
        "",
        f"- Prices are list prices per million tokens{f', checked {prices_checked}' if prices_checked else ''}. "
        "Cost per case estimates new traffic: input is priced as on the first try, because repeating a prompt earns "
        "a prompt-cache discount that a new case would not get. Output is averaged over every try.",
        f"- This run spent {_money(ev.candidate_spend + ev.judge_spend)} on new calls: "
        f"{_money(ev.candidate_spend)} on model answers and {_money(ev.judge_spend)} on the judge.",
    ]
    for model in m.models:
        if model.price_source:
            lines.append(f"- {model.label}: {_money(model.input_per_million)} in, {_money(model.output_per_million)} out. Source: {model.price_source}")
    lines += [
        "",
        "## Revisit",
        "",
        "Run Model Fit again when any of these change. The gate file goes stale on the first three by itself.",
        "",
        "- The prompt, output schema, checks or gate rules (`task.json`).",
        "- The cases (`cases.jsonl`), for example after a new failure in production.",
        "- Your labels, if the judge's trust status should change.",
        "- Prices, or a new model in your Foundry resource.",
        "",
        "## Owner",
        "",
        "_Name the person accountable for this decision._",
        "",
        "## Fingerprint",
        "",
        f"- Task hash: `{m.task_hash}`",
        f"- Prompt hash: `{m.prompt_hash}`",
        f"- Dataset hash: `{m.dataset_hash}`",
        "",
    ]
    return "\n".join(lines)


def gate_document(ev: RunEvaluation, labels: dict[str, Label]) -> dict[str, Any]:
    m = ev.manifest
    rec = ev.recommendation
    chosen = ev.model(rec.model_id) if rec.model_id else None
    summary = ev.summary(rec.model_id) if rec.model_id else None
    return {
        "version": GATE_VERSION,
        "task": m.task.name,
        "decision": "approved" if chosen else "none",
        "model_id": chosen.id if chosen else None,
        "deployment": chosen.deployment if chosen else None,
        "label": chosen.label if chosen else None,
        "reason": rec.detail,
        "task_hash": m.task_hash,
        "prompt_hash": m.prompt_hash,
        "dataset_hash": m.dataset_hash,
        "labels_hash": labels_hash(labels),
        "source_run": m.run_id,
        "decided_at": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "repetitions": m.repetitions,
        "rules": m.task.gate.model_dump(),
        "judge": {
            cid: {"trusted": cal.trusted, "compared": cal.compared, "agreement": cal.agreement}
            for cid, cal in ev.calibrations.items()
        },
        "evidence": None if summary is None else {
            "pass_rate": summary.pass_rate,
            "consistency": summary.consistency,
            "critical_failures": len(summary.critical_failures),
            "error_rate": summary.error_rate,
            "p95_ms": summary.p95_ms,
            "cost_per_1k_cases": summary.cost_per_1k,
        },
    }


def write_gate(workspace: Workspace, ev: RunEvaluation) -> dict[str, Any]:
    document = gate_document(ev, workspace.load_labels())
    workspace.gate_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    return document


@dataclass
class GateCheck:
    status: Literal["pass", "fail", "stale"]
    messages: list[str]

    @property
    def exit_code(self) -> int:
        return {"pass": 0, "fail": 1, "stale": 2}[self.status]


def check_gate(workspace: Workspace, deployment: str | None = None) -> GateCheck:
    """For CI: is the approved model still approved for the task as it is now?"""
    if not workspace.gate_path.exists():
        return GateCheck("fail", [f"There is no gate file ({workspace.gate_path.name}) yet. Save one from a finished run first."])
    try:
        gate = json.loads(workspace.gate_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return GateCheck("fail", [f"{workspace.gate_path.name} is not valid JSON: {exc}"])
    if gate.get("version") != GATE_VERSION:
        return GateCheck("fail", [f"unsupported gate file version {gate.get('version')}"])

    task = workspace.load_task()
    cases = workspace.load_cases()
    stale: list[str] = []
    if task.prompt_hash != gate.get("prompt_hash"):
        stale.append("the prompt or output schema changed")
    elif task.task_hash != gate.get("task_hash"):
        stale.append("the checks or gate rules changed")
    if dataset_hash(cases) != gate.get("dataset_hash"):
        stale.append("the cases changed")
    if stale:
        return GateCheck("stale", [f"Stale: {', '.join(stale)} since run {gate.get('source_run')}. Run Model Fit again."])

    if gate.get("decision") != "approved":
        return GateCheck("fail", [f"No model is approved for this task: {gate.get('reason', '')}".strip()])
    approved = gate.get("deployment")
    if deployment is not None and deployment != approved:
        return GateCheck("fail", [f"This build uses '{deployment}', but the approved deployment is '{approved}'."])
    return GateCheck("pass", [f"Approved: {gate.get('label')} ('{approved}'), from run {gate.get('source_run')}."])
