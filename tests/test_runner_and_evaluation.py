import asyncio
import json

import pytest

from model_fit.domain import Usage
from model_fit.evaluation import evaluate_run, percentile
from model_fit.judge import calibrate
from model_fit.domain import CheckSpec, GateSpec
from model_fit.provider import ProviderReply, ReplyCache
from model_fit.runner import RunRequest, execute_run

from conftest import MODELS, FakeProvider, correct_answer, make_workspace


async def run(workspace, provider, models=("big", "small"), reps=2, **kw):
    request = RunRequest(model_ids=list(models), repetitions=reps, **kw)
    manifest = await execute_run(workspace, request, provider, cache=ReplyCache(workspace.cache_dir))
    return manifest, evaluate_run(workspace.load_run(manifest.run_id), workspace.load_labels())


async def test_cheapest_model_that_passes_is_recommended(workspace):
    manifest, ev = await run(workspace, FakeProvider())
    assert manifest.status == "complete"
    assert all(s.on_nice_list for s in ev.summaries)
    assert ev.recommendation.model_id == "small"
    assert ev.recommendation.savings_vs_baseline == pytest.approx(0.9)
    assert ev.summary("small").cost_per_1k == pytest.approx(1.4)


async def test_verdicts_nice_naughty_checked_twice_and_error(workspace):
    def behaviour(deployment, text, n):
        if deployment != "small":
            return correct_answer(text)
        if "refund 10" in text:  # c1, critical: always wrong
            return {"label": "other", "amount": None, "reply": "hi"}
        if "refund 5" in text:  # c3: wrong on one repetition only
            behaviour.seen = getattr(behaviour, "seen", 0) + 1
            return correct_answer(text) if behaviour.seen == 1 else {"label": "refund", "amount": 6.0, "reply": "hi"}
        return ProviderReply(status="error", error="HTTP 500 boom", attempts=5)  # c2: provider error

    _, ev = await run(workspace, FakeProvider(behaviour))
    verdicts = {cid: ev.cells[("small", cid)].verdict for cid in ("c1", "c2", "c3")}
    assert verdicts == {"c1": "naughty", "c2": "error", "c3": "checked_twice"}
    small = ev.summary("small")
    assert small.critical_failures == ["c1"]
    assert small.consistency == pytest.approx(0.5)  # c1 consistent, c3 not; c2 has no valid repetitions
    assert small.error_rate == pytest.approx(2 / 6)
    assert not small.on_nice_list
    failed = {r.rule for r in small.failed_rules}
    assert {"Pass rate", "Critical cases", "Errors"} <= failed
    assert ev.recommendation.model_id == "big"


async def test_untrusted_judge_is_advisory_and_trusted_judge_counts(workspace):
    _, ev = await run(workspace, FakeProvider(judge_verdict="naughty"))
    # With no labels the judge is advisory: its "naughty" verdicts change nothing.
    assert ev.calibrations["reply_quality"].trusted is False
    assert all(s.on_nice_list for s in ev.summaries)
    outcome = next(o for o in ev.cells[("small", "c1")].reps[0].checks if o.check_id == "reply_quality")
    assert outcome.status == "advisory_fail"

    # Label two judged texts the same way the judge did: now it is trusted and its verdicts count.
    for rep in (ev.cells[("small", "c1")].reps[0], ev.cells[("small", "c2")].reps[0]):
        judged = rep.judged["reply_quality"]
        workspace.save_label(target_hash=judged.target_hash, check_id="reply_quality", case_id=rep.call.case_id,
                             model_id="small", verdict="naughty")
    ev = evaluate_run(workspace.load_run(ev.manifest.run_id), workspace.load_labels())
    assert ev.calibrations["reply_quality"].trusted is True
    assert ev.summary("small").nice == 0
    assert ev.recommendation.model_id is None


async def test_identical_text_is_judged_once_per_run(workspace):
    provider = FakeProvider()
    await run(workspace, provider, models=("small",), reps=2)
    judge_calls = [c for c in provider.calls if c["model"] == "judge"]
    assert len(judge_calls) == 3  # three cases; the second repetition reuses the cached verdict


async def test_second_run_is_served_from_cache_for_free(workspace):
    await run(workspace, FakeProvider(), models=("small",))
    second = FakeProvider()
    manifest, ev = await run(workspace, second, models=("small",))
    assert second.calls == []
    assert manifest.spend_usd == 0
    assert ev.summary("small").cost_per_case is not None  # cost per case still reflects list price


async def test_budget_stops_the_run_and_the_model_fails_completeness(workspace):
    manifest, ev = await run(workspace, FakeProvider(), models=("big",), reps=2, budget_usd=0.02, use_cache=False, judge_enabled=False)
    assert manifest.status == "budget_reached"
    big = ev.summary("big")
    assert big.skipped_calls > 0
    assert any(r.rule == "Complete run" and not r.passed for r in big.rules)


async def test_stop_event_skips_remaining_calls(workspace):
    stop = asyncio.Event()
    stop.set()
    request = RunRequest(model_ids=["small"], repetitions=1, judge_enabled=False)
    manifest = await execute_run(workspace, request, FakeProvider(), stop=stop)
    assert manifest.status == "stopped"
    calls = workspace.load_run(manifest.run_id).calls
    assert calls and all(c.status == "skipped" for c in calls)


async def test_every_call_is_recorded_with_lineage(workspace):
    manifest, _ = await run(workspace, FakeProvider(), models=("small",), reps=1)
    calls = workspace.load_run(manifest.run_id).calls
    candidate = [c for c in calls if c.kind == "candidate"]
    judge = [c for c in calls if c.kind == "judge"]
    assert len(candidate) == 3 and len(judge) == 3
    assert all(c.request_hash and c.usage.input_tokens and c.cost_usd > 0 for c in candidate)
    assert all(j.target_model_id == "small" and j.target_hash for j in judge)
    assert manifest.dataset_hash and manifest.prompt_hash and manifest.task_hash


def test_calibration_arithmetic():
    check = CheckSpec(id="j", type="judge", label="J", field="reply", rubric="r")
    gate = GateSpec(judge_min_labels=4, judge_min_agreement=0.75)
    human = {"a": "nice", "b": "nice", "c": "naughty", "d": "naughty"}
    judge = {"a": "nice", "b": "nice", "c": "naughty", "d": "nice"}
    cal = calibrate(check, gate, human, judge)
    assert cal.compared == 4 and cal.agree == 3 and cal.agreement == 0.75
    # observed 0.75, chance 0.5*0.75 + 0.5*0.25 = 0.5, kappa = 0.25 / 0.5
    assert cal.kappa == pytest.approx(0.5)
    assert cal.trusted
    assert not calibrate(check, gate, {"a": "nice"}, judge).trusted


def test_percentile_is_nearest_rank():
    assert percentile([], 95) is None
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95) == 10
    assert percentile([5, 1, 3], 50) == 3


async def test_a_block_passes_only_where_the_task_says_a_human_takes_over(tmp_path):
    from conftest import CASES, TASK, make_workspace

    task = json.loads(json.dumps(TASK))
    task["blocked_passes_when"] = {"expected": "label", "equals": "refund"}
    ws = make_workspace(tmp_path / "blocked", task=task)

    def behaviour(deployment, text, n):
        if "refund 10" in text or "hello" in text:
            return ProviderReply(status="error", blocked=True, http_status=400, attempts=1, error="blocked by the content filter (jailbreak)")
        return correct_answer(text)

    _, ev = await run(ws, FakeProvider(behaviour), models=("small",), reps=1, judge_enabled=False)
    assert ev.cells[("small", "c1")].verdict == "nice"     # blocked, and the case expects the escalation path
    assert ev.cells[("small", "c2")].verdict == "naughty"  # blocked on a case that should have been answered
    small = ev.summary("small")
    assert small.blocked_calls == 2 and small.error_rate == 0
    assert small.check_failures == {"content_filter": 1}


class SlowJudgeProvider(FakeProvider):
    """A judge that takes time to answer, so identical requests can overlap."""

    async def complete(self, body):
        if body.get("response_format", {}).get("json_schema", {}).get("name") == "judge_verdict":
            await asyncio.sleep(0.01)
        return await super().complete(body)


async def test_identical_replies_are_judged_once_even_when_queued_together(workspace):
    # First run fills the cache with the model answers; both repetitions of each case give the same reply.
    await run(workspace, FakeProvider(), models=("big",), judge_enabled=False)
    # Now every answer comes from the cache at once, so all judge requests are queued before any is answered.
    provider = SlowJudgeProvider()
    manifest, _ = await run(workspace, provider, models=("big",))
    assert len(provider.calls) == 3  # one judge call per case, not per repetition
    judge_calls = [c for c in workspace.load_run(manifest.run_id).calls if c.kind == "judge"]
    assert len(judge_calls) == 6 and sum(c.cache_hit for c in judge_calls) == 3


async def test_cost_estimate_ignores_the_cache_discount_from_repeating_a_prompt(tmp_path):
    models = json.loads(json.dumps(MODELS))
    for m in models["models"]:
        m["cached_input_per_million"] = m["input_per_million"] / 10
    workspace = make_workspace(tmp_path / "ws", models=models)
    seen = {}

    def behaviour(deployment, text, n):
        # Like a provider's prompt cache: the second time it sees a prompt, most of it is billed at the cached rate.
        seen[(deployment, text)] = seen.get((deployment, text), 0) + 1
        cached = 900 if seen[(deployment, text)] > 1 else 0
        return ProviderReply(status="ok", http_status=200, text=json.dumps(correct_answer(text)), latency_ms=100,
                             usage=Usage(input_tokens=1000, cached_input_tokens=cached, output_tokens=100))

    manifest, ev = await run(workspace, FakeProvider(behaviour), models=("small",), reps=3, judge_enabled=False)
    calls = [c for c in workspace.load_run(manifest.run_id).calls if c.kind == "candidate"]
    assert any(c.usage.cached_input_tokens == 900 for c in calls)
    # A new case pays full input price: 1,000 input tokens at $1 and 100 output tokens at $4 per million, times 1,000.
    assert ev.summary("small").cost_per_1k == pytest.approx(1.4)
    # What the run really spent still includes the discount.
    assert ev.summary("small").spend_usd == pytest.approx(sum(c.cost_usd for c in calls))
    assert ev.summary("small").spend_usd < 9 * 0.0014
