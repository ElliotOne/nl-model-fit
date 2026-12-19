"""The demo workspace must be self-consistent: a perfect answer passes every check on every case."""

import importlib.util
import json
import sys
from pathlib import Path

from model_fit.checks import evaluate_deterministic
from model_fit.prompts import missing_inputs
from model_fit.workspace import Workspace

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "christmas-returns"


def load_builder():
    spec = importlib.util.spec_from_file_location("build_christmas_cases", ROOT / "scripts" / "build_christmas_cases.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up while the class is built
    spec.loader.exec_module(module)
    return module


def test_cases_file_matches_the_generator():
    assert (EXAMPLE / "cases.jsonl").read_text(encoding="utf-8") == load_builder().build()


def test_example_loads_and_every_prompt_input_exists():
    ws = Workspace(EXAMPLE, environ={})
    task, cases, config = ws.load_task(), ws.load_cases(), ws.load_models()
    assert len(cases) >= 40
    assert missing_inputs(task, cases) == []
    assert config.judge and config.judge.model == "gpt-6-sol"
    assert task.baseline_model in {m.id for m in config.models}
    assert sum("critical" in c.tags for c in cases) >= 8


def test_a_perfect_answer_passes_every_deterministic_check():
    ws = Workspace(EXAMPLE, environ={})
    task = ws.load_task()
    for case in ws.load_cases():
        e = case.expected
        answer = {k: e[k] for k in ("intent", "order_id", "gift", "return_eligible", "refund_amount", "refund_method", "needs_human")}
        answer["reply"] = "Thank you. " + " ".join(e["must_mention"])
        _, outcomes = evaluate_deterministic(task, case, json.dumps(answer))
        failed = [(o.check_id, o.detail) for o in outcomes if o.status == "fail"]
        assert not failed, (case.id, failed)
