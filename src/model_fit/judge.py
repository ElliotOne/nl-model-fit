"""The AI judge grades free text that code cannot check, such as the tone of a reply.

It only proposes a verdict. Its verdicts count towards the gate only after it has agreed with
enough of your own labels; until then they are shown as advisory and change nothing.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from .checks import parse_output
from .domain import Case, CheckSpec, GateSpec, TaskSpec, canonical_hash
from .prompts import render

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdict", "reason"],
    "properties": {
        "verdict": {"type": "string", "enum": ["nice", "naughty"]},
        "reason": {"type": "string"},
    },
}

JUDGE_SYSTEM = """You review one field of an AI system's output against a rubric.
Answer "nice" only if the field meets every point of the rubric. Otherwise answer "naughty".
Review only the field you are given. Code has already checked the decision fields; treat the
correct decision below as fact, not as something to grade.
Give a one-sentence reason that names the rubric point that failed, or "Meets the rubric."."""


def target_hash(case_id: str, check_id: str, value: Any) -> str:
    """Identifies the exact text being judged, so a label follows the text, not the run."""
    return canonical_hash({"case": case_id, "check": check_id, "value": value})


def judge_messages(task: TaskSpec, case: Case, check: CheckSpec, value: Any) -> list[dict[str, str]]:
    decision = {k: v for k, v in case.expected.items() if k != check.field}
    parts = [
        f"## Rubric\n{check.rubric}",
        f"## The instructions the system followed\n{render(task.prompt.system, case.input)}",
        f"## The request the system answered\n{render(task.prompt.user, case.input)}",
        f"## Correct decision for this case\n{json.dumps(decision, ensure_ascii=False, indent=2)}",
    ]
    if case.facts:
        parts.append(f"## Facts behind the decision\n{json.dumps(case.facts, ensure_ascii=False, indent=2)}")
    parts.append(f"## Field to review: {check.field}\n{value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}")
    user = "\n\n".join(parts)
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def parse_judge(text: str | None) -> tuple[str | None, str]:
    parsed, error = parse_output(text)
    if parsed is None:
        return None, error or "no verdict"
    verdict = parsed.get("verdict")
    if verdict not in ("nice", "naughty"):
        return None, f"unexpected verdict {verdict!r}"
    return verdict, str(parsed.get("reason") or "")


class Calibration(BaseModel):
    check_id: str
    labelled: int
    compared: int
    agree: int
    agreement: float | None
    kappa: float | None
    trusted: bool
    reason: str


def calibrate(check: CheckSpec, gate: GateSpec, human: dict[str, str], judge: dict[str, str]) -> Calibration:
    """Compare the judge with your labels on the same texts. Plain arithmetic decides trust."""
    pairs = [(human[h], judge[h]) for h in human if h in judge]
    compared = len(pairs)
    agree = sum(1 for a, b in pairs if a == b)
    agreement = agree / compared if compared else None
    kappa = None
    if compared:
        h_nice = sum(1 for a, _ in pairs if a == "nice") / compared
        j_nice = sum(1 for _, b in pairs if b == "nice") / compared
        expected = h_nice * j_nice + (1 - h_nice) * (1 - j_nice)
        kappa = (agreement - expected) / (1 - expected) if expected < 1 else None
    if compared < gate.judge_min_labels:
        trusted = False
        reason = f"{compared} of the {gate.judge_min_labels} labels needed so far. Its verdicts are advisory."
    elif agreement is not None and agreement >= gate.judge_min_agreement:
        trusted = True
        reason = f"Agrees with you on {agree} of {compared} labelled answers ({agreement:.0%}). Its verdicts count."
    else:
        trusted = False
        reason = (
            f"Agrees with you on {agree} of {compared} labelled answers ({(agreement or 0):.0%}); "
            f"the bar is {gate.judge_min_agreement:.0%}. Its verdicts are advisory."
        )
    return Calibration(
        check_id=check.id,
        labelled=len(human),
        compared=compared,
        agree=agree,
        agreement=agreement,
        kappa=kappa,
        trusted=trusted,
        reason=reason,
    )
