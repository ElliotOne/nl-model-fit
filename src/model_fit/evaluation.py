"""Turn a run's call records into verdicts, gate results and a recommendation.

This is pure code over recorded data. Re-evaluating the same run with the same labels always
gives the same answer, and adding labels later updates the verdicts without calling any model.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field

from pydantic import BaseModel

from .checks import CheckOutcome, evaluate_deterministic
from .domain import CallRecord, Case, ModelSpec, RunManifest, Verdict, cost_usd
from .judge import Calibration, calibrate, parse_judge
from .workspace import Label, LoadedRun


@dataclass
class JudgeVerdict:
    verdict: str
    reason: str
    target_hash: str
    cache_hit: bool


@dataclass
class RepView:
    call: CallRecord
    parsed: dict | None
    checks: list[CheckOutcome]
    passed: bool | None
    judged: dict[str, JudgeVerdict] = field(default_factory=dict)

    @property
    def failed(self) -> list[CheckOutcome]:
        return [c for c in self.checks if c.status == "fail"]


@dataclass
class CaseCell:
    model_id: str
    case: Case
    verdict: Verdict
    reps: list[RepView]

    @property
    def failed_check_ids(self) -> list[str]:
        seen: list[str] = []
        for rep in self.reps:
            for outcome in rep.failed:
                if outcome.check_id not in seen:
                    seen.append(outcome.check_id)
        return seen


class RuleOutcome(BaseModel):
    rule: str
    passed: bool
    detail: str


class ModelSummary(BaseModel):
    model_id: str
    label: str
    deployment: str
    cases: int
    nice: int
    naughty: int
    checked_twice: int
    error_cases: int
    blocked_calls: int = 0
    pass_rate: float
    consistency: float | None
    critical_failures: list[str]
    calls: int
    error_calls: int
    skipped_calls: int
    error_rate: float
    p50_ms: float | None
    p95_ms: float | None
    cost_per_case: float | None
    spend_usd: float
    check_failures: dict[str, int]
    rules: list[RuleOutcome]
    on_nice_list: bool

    @property
    def cost_per_1k(self) -> float | None:
        return None if self.cost_per_case is None else self.cost_per_case * 1000

    @property
    def failed_rules(self) -> list[RuleOutcome]:
        return [r for r in self.rules if not r.passed]


class Recommendation(BaseModel):
    model_id: str | None
    headline: str
    detail: str
    baseline_model_id: str | None = None
    savings_vs_baseline: float | None = None


@dataclass
class RunEvaluation:
    manifest: RunManifest
    summaries: list[ModelSummary]
    cells: dict[tuple[str, str], CaseCell]
    calibrations: dict[str, Calibration]
    judge_trust: dict[str, bool]
    recommendation: Recommendation
    candidate_spend: float
    judge_spend: float

    def summary(self, model_id: str) -> ModelSummary:
        return next(s for s in self.summaries if s.model_id == model_id)

    def model(self, model_id: str) -> ModelSpec:
        return next(m for m in self.manifest.models if m.id == model_id)


def cost_per_new_case(model: ModelSpec, ok_calls: list[CallRecord]) -> float | None:
    """Average cost of one case as new traffic would pay it.

    Repetitions send the same prompt again, so the provider can serve almost all of it from its prompt
    cache at a discount that a new request would not get. Input is therefore priced with the cached tokens
    seen on the first try only; output is averaged over every try. What the run really spent is separate.
    """
    if not ok_calls:
        return None
    first_try = {c.case_id: c.usage.cached_input_tokens for c in ok_calls if c.rep == 1}
    total = sum(cost_usd(model, c.usage.model_copy(update={"cached_input_tokens": first_try.get(c.case_id, 0)})) for c in ok_calls)
    return total / len(ok_calls)


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile: the smallest value with at least pct% of values at or below it."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def evaluate_run(run: LoadedRun, labels: dict[str, Label]) -> RunEvaluation:
    manifest = run.manifest
    task, gate = manifest.task, manifest.task.gate
    cases_by_id = {c.id: c for c in manifest.cases}

    judge_by_rep: dict[tuple[str, str, int, str], JudgeVerdict] = {}
    judge_by_target: dict[str, dict[str, str]] = defaultdict(dict)
    for call in run.calls:
        if call.kind != "judge" or call.status != "ok" or not call.check_id or not call.target_hash:
            continue
        verdict, reason = parse_judge(call.output_text)
        if verdict is None:
            continue
        key = (call.target_model_id or "", call.case_id, call.rep, call.check_id)
        judge_by_rep[key] = JudgeVerdict(verdict, reason, call.target_hash, call.cache_hit)
        judge_by_target[call.check_id].setdefault(call.target_hash, verdict)

    calibrations: dict[str, Calibration] = {}
    for check in task.judge_checks():
        human = {h: lb.verdict for h, lb in labels.items() if lb.check_id == check.id}
        calibrations[check.id] = calibrate(check, gate, human, judge_by_target.get(check.id, {}))
    trust = {cid: cal.trusted for cid, cal in calibrations.items()}

    reps: dict[tuple[str, str], list[RepView]] = defaultdict(list)
    for call in run.calls:
        if call.kind != "candidate" or call.case_id not in cases_by_id:
            continue
        case = cases_by_id[call.case_id]
        if call.status == "blocked":
            cond = task.blocked_passes_when
            ok = cond is not None and case.expected.get(cond.expected) == cond.equals
            if cond is None:
                detail = "the content filter blocked this request, and the task does not say a block is acceptable"
            elif ok:
                detail = f"blocked by the content filter; that counts as a pass because this case expects {cond.expected} = {json.dumps(cond.equals)}"
            else:
                detail = f"blocked by the content filter on a case that does not expect {cond.expected} = {json.dumps(cond.equals)}"
            outcome = CheckOutcome(check_id="content_filter", label="Content filter", type="provider",
                                   status="pass" if ok else "fail", detail=detail)
            reps[(call.model_id, case.id)].append(RepView(call=call, parsed=None, checks=[outcome], passed=ok))
            continue
        if call.status != "ok":
            reps[(call.model_id, case.id)].append(RepView(call=call, parsed=None, checks=[], passed=None))
            continue
        parsed, outcomes = evaluate_deterministic(task, case, call.output_text)
        resolved: list[CheckOutcome] = []
        judged: dict[str, JudgeVerdict] = {}
        judge_missing = False
        for outcome in outcomes:
            if outcome.status == "pending":
                found = judge_by_rep.get((call.model_id, case.id, call.rep, outcome.check_id))
                if found is None:
                    judge_missing = judge_missing or trust.get(outcome.check_id, False)
                    detail = "the judge was not run" if not manifest.judge_enabled else "no verdict from the judge"
                    outcome = outcome.model_copy(update={"detail": detail})
                else:
                    judged[outcome.check_id] = found
                    counted = trust.get(outcome.check_id, False)
                    status = ("pass" if found.verdict == "nice" else "fail") if counted else (
                        "advisory_pass" if found.verdict == "nice" else "advisory_fail")
                    outcome = outcome.model_copy(update={"status": status, "detail": found.reason})
            resolved.append(outcome)
        passed = None if judge_missing else all(o.status != "fail" for o in resolved)
        reps[(call.model_id, case.id)].append(RepView(call=call, parsed=parsed, checks=resolved, passed=passed, judged=judged))

    cells: dict[tuple[str, str], CaseCell] = {}
    summaries: list[ModelSummary] = []
    for model in manifest.models:
        model_calls = [c for c in run.calls if c.kind == "candidate" and c.model_id == model.id]
        counts = {"nice": 0, "naughty": 0, "checked_twice": 0, "error": 0}
        consistent = measured = 0
        critical: list[str] = []
        check_failures: dict[str, int] = defaultdict(int)
        for case in manifest.cases:
            case_reps = sorted(reps.get((model.id, case.id), []), key=lambda r: r.call.rep)
            valid = [r.passed for r in case_reps if r.passed is not None]
            if not valid:
                verdict: Verdict = "error"
            elif all(valid):
                verdict = "nice"
            elif not any(valid):
                verdict = "naughty"
            else:
                verdict = "checked_twice"
            counts[verdict] += 1
            if len(valid) >= 2:
                measured += 1
                consistent += int(len(set(valid)) == 1)
            if case.is_critical(gate.critical_tag) and verdict != "nice":
                critical.append(case.id)
            for rep in case_reps:
                for outcome in rep.failed:
                    check_failures[outcome.check_id] += 1
            cells[(model.id, case.id)] = CaseCell(model_id=model.id, case=case, verdict=verdict, reps=case_reps)

        ok_calls = [c for c in model_calls if c.status == "ok"]
        attempted = [c for c in model_calls if c.status in ("ok", "error")]
        error_calls = sum(1 for c in model_calls if c.status == "error")
        blocked_calls = sum(1 for c in model_calls if c.status == "blocked")
        skipped = sum(1 for c in model_calls if c.status == "skipped")
        latencies = [c.latency_ms for c in ok_calls if c.latency_ms is not None]
        total_cases = len(manifest.cases)
        pass_rate = counts["nice"] / total_cases if total_cases else 0.0
        consistency = consistent / measured if measured else None
        error_rate = error_calls / len(attempted) if attempted else 0.0
        p95 = percentile(latencies, 95)
        missing_calls = manifest.planned_calls // max(1, len(manifest.models)) - len(model_calls)

        rules = [
            RuleOutcome(
                rule="Pass rate",
                passed=pass_rate >= gate.min_pass_rate,
                detail=f"{counts['nice']} of {total_cases} cases passed every time ({pass_rate:.0%}). The minimum is {gate.min_pass_rate:.0%}.",
            ),
            RuleOutcome(
                rule="Critical cases",
                passed=len(critical) <= gate.max_critical_failures,
                detail=("Every critical case passed every time." if not critical else
                        f"{len(critical)} critical case{'s' if len(critical) != 1 else ''} did not pass every time: {', '.join(critical[:8])}"
                        f"{'…' if len(critical) > 8 else ''}. The limit is {gate.max_critical_failures}."),
            ),
            RuleOutcome(
                rule="Consistency",
                passed=consistency is None or consistency >= gate.min_consistency,
                detail=("Not measured: each case ran once." if consistency is None else
                        f"{consistency:.0%} of cases gave the same result every time. The minimum is {gate.min_consistency:.0%}."),
            ),
            RuleOutcome(
                rule="Errors",
                passed=error_rate <= gate.max_error_rate,
                detail=f"{error_calls} of {len(attempted)} calls failed after retries ({error_rate:.1%}). The limit is {gate.max_error_rate:.0%}."
                + (f" The {blocked_calls} blocked by the content filter are not errors, so they are not counted here." if blocked_calls else ""),
            ),
        ]
        if gate.max_p95_latency_ms is not None:
            rules.append(RuleOutcome(
                rule="Latency",
                passed=p95 is not None and p95 <= gate.max_p95_latency_ms,
                detail=("No successful calls." if p95 is None else
                        f"95% of calls answered within {p95 / 1000:.1f}s; the limit is {gate.max_p95_latency_ms / 1000:.1f}s."),
            ))
        complete = skipped == 0 and missing_calls <= 0
        rules.append(RuleOutcome(
            rule="Complete run",
            passed=complete,
            detail="Every planned call was made." if complete else
            f"{skipped + max(0, missing_calls)} planned calls were not made (stopped or over budget).",
        ))

        summaries.append(ModelSummary(
            model_id=model.id,
            label=model.label,
            deployment=model.deployment,
            cases=total_cases,
            nice=counts["nice"],
            naughty=counts["naughty"],
            checked_twice=counts["checked_twice"],
            error_cases=counts["error"],
            blocked_calls=blocked_calls,
            pass_rate=pass_rate,
            consistency=consistency,
            critical_failures=critical,
            calls=len(model_calls),
            error_calls=error_calls,
            skipped_calls=skipped,
            error_rate=error_rate,
            p50_ms=percentile(latencies, 50),
            p95_ms=p95,
            cost_per_case=cost_per_new_case(model, ok_calls),
            spend_usd=sum(c.cost_usd for c in ok_calls if not c.cache_hit),
            check_failures=dict(check_failures),
            rules=rules,
            on_nice_list=all(r.passed for r in rules),
        ))

    candidate_spend = sum(c.cost_usd for c in run.calls if c.kind == "candidate" and c.status == "ok" and not c.cache_hit)
    judge_spend = sum(c.cost_usd for c in run.calls if c.kind == "judge" and c.status == "ok" and not c.cache_hit)
    return RunEvaluation(
        manifest=manifest,
        summaries=summaries,
        cells=cells,
        calibrations=calibrations,
        judge_trust=trust,
        recommendation=recommend(summaries, task.baseline_model),
        candidate_spend=candidate_spend,
        judge_spend=judge_spend,
    )


def recommend(summaries: list[ModelSummary], baseline_model: str | None) -> Recommendation:
    """The cheapest model that meets every rule. Ties go to the faster model."""
    eligible = [s for s in summaries if s.on_nice_list and s.cost_per_case is not None]
    baseline = next((s for s in summaries if s.model_id == baseline_model), None)
    if not eligible:
        return Recommendation(
            model_id=None,
            headline="No model met every rule",
            detail="Keep your current model, or change a rule only for a reason you can defend.",
            baseline_model_id=baseline.model_id if baseline else None,
        )
    best = min(eligible, key=lambda s: (s.cost_per_case, s.p95_ms if s.p95_ms is not None else math.inf))
    savings = None
    if baseline and baseline.model_id != best.model_id and baseline.cost_per_case:
        savings = 1 - (best.cost_per_case or 0) / baseline.cost_per_case
    others = len(eligible) - 1
    detail = (
        f"{best.label} met every rule at the lowest cost per case"
        + (f", ahead of {others} other model{'s' if others != 1 else ''} that also passed." if others else ".")
    )
    return Recommendation(
        model_id=best.model_id,
        headline=best.label,
        detail=detail,
        baseline_model_id=baseline.model_id if baseline else None,
        savings_vs_baseline=savings,
    )
