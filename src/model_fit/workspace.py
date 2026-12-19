"""A workspace is a folder of plain files you can review and commit.

    task.json        the prompt, output schema, checks and gate rules
    cases.jsonl      one case per line: input, expected output, tags
    models.json      the provider and the models to compare, with prices
    labels.json      your own judgements, used to calibrate the AI judge
    runs/<run_id>/   manifest.json and calls.jsonl for every run
    .modelfit/cache  cached model replies (safe to delete)
"""

from __future__ import annotations

import csv
import io
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from .domain import Case, CallRecord, ModelsConfig, RunManifest, TaskSpec


class WorkspaceError(Exception):
    pass


class Label(BaseModel):
    target_hash: str
    check_id: str
    case_id: str
    model_id: str
    verdict: Literal["nice", "naughty"]
    labelled_at: str
    note: str | None = None


@dataclass
class ImportReport:
    cases: list[Case]
    errors: list[str]

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass
class LoadedRun:
    manifest: RunManifest
    calls: list[CallRecord]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _validation_message(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        where = ".".join(str(p) for p in err["loc"]) or "value"
        parts.append(f"{where}: {err['msg']}")
    return "; ".join(parts)


class Workspace:
    def __init__(self, root: Path, environ: Mapping[str, str] | None = None) -> None:
        self.root = root.resolve()
        self._environ = os.environ if environ is None else environ
        if not self.root.is_dir():
            raise WorkspaceError(f"workspace folder not found: {self.root}")

    # -- paths -----------------------------------------------------------------------------------

    @property
    def task_path(self) -> Path:
        return self.root / "task.json"

    @property
    def cases_path(self) -> Path:
        return self.root / "cases.jsonl"

    @property
    def models_path(self) -> Path:
        return self.root / "models.json"

    @property
    def labels_path(self) -> Path:
        return self.root / "labels.json"

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    @property
    def cache_dir(self) -> Path:
        return self.root / ".modelfit" / "cache"

    @property
    def gate_path(self) -> Path:
        return self.root / "modelfit.gate.json"

    # -- task ------------------------------------------------------------------------------------

    def load_task(self) -> TaskSpec:
        try:
            return TaskSpec.model_validate_json(self.task_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise WorkspaceError(f"missing {self.task_path.name}") from exc
        except ValidationError as exc:
            raise WorkspaceError(f"{self.task_path.name}: {_validation_message(exc)}") from exc

    def save_task(self, task: TaskSpec) -> None:
        self._write_json(self.task_path, task.model_dump(mode="json", exclude_none=True))

    # -- cases -----------------------------------------------------------------------------------

    def load_cases(self) -> list[Case]:
        if not self.cases_path.exists():
            return []
        report = parse_jsonl(self.cases_path.read_text(encoding="utf-8"))
        if not report.ok:
            raise WorkspaceError(f"{self.cases_path.name}: " + "; ".join(report.errors[:5]))
        return report.cases

    def save_cases(self, cases: list[Case]) -> None:
        ids = [c.id for c in cases]
        if len(ids) != len(set(ids)):
            raise WorkspaceError("case ids must be unique")
        lines = [c.model_dump_json(exclude_none=True) for c in cases]
        self._write_text(self.cases_path, "\n".join(lines) + ("\n" if lines else ""))

    def import_cases(self, report: ImportReport, mode: Literal["append", "replace"]) -> list[Case]:
        if not report.ok:
            raise WorkspaceError("fix the import errors first")
        merged = report.cases if mode == "replace" else self.load_cases() + report.cases
        ids = [c.id for c in merged]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise WorkspaceError("these case ids already exist: " + ", ".join(duplicates[:10]))
        self.save_cases(merged)
        return merged

    # -- models ----------------------------------------------------------------------------------

    def load_models(self) -> ModelsConfig:
        try:
            raw = json.loads(self.models_path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise WorkspaceError(f"missing {self.models_path.name}") from exc
        except json.JSONDecodeError as exc:
            raise WorkspaceError(f"{self.models_path.name}: {exc}") from exc
        provider = raw.setdefault("provider", {})
        if value := self._environ.get("MODELFIT_FOUNDRY_ENDPOINT"):
            provider["endpoint"] = value
        if value := self._environ.get("MODELFIT_FOUNDRY_AUTH"):
            provider["auth"] = value
        if value := self._environ.get("MODELFIT_BUDGET_USD"):
            raw["budget_usd"] = float(value)
        try:
            return ModelsConfig.model_validate(raw)
        except ValidationError as exc:
            raise WorkspaceError(f"{self.models_path.name}: {_validation_message(exc)}") from exc

    def save_models_text(self, text: str) -> ModelsConfig:
        try:
            config = ModelsConfig.model_validate_json(text)
        except ValidationError as exc:
            raise WorkspaceError(_validation_message(exc)) from exc
        self._write_json(self.models_path, json.loads(text))
        return config

    # -- labels ----------------------------------------------------------------------------------

    def load_labels(self) -> dict[str, Label]:
        if not self.labels_path.exists():
            return {}
        raw = json.loads(self.labels_path.read_text(encoding="utf-8"))
        labels = [Label.model_validate(item) for item in raw.get("labels", [])]
        return {label.target_hash: label for label in labels}

    def save_label(
        self,
        *,
        target_hash: str,
        check_id: str,
        case_id: str,
        model_id: str,
        verdict: Literal["nice", "naughty"] | None,
    ) -> None:
        labels = self.load_labels()
        if verdict is None:
            labels.pop(target_hash, None)
        else:
            labels[target_hash] = Label(
                target_hash=target_hash,
                check_id=check_id,
                case_id=case_id,
                model_id=model_id,
                verdict=verdict,
                labelled_at=_now(),
            )
        ordered = sorted(labels.values(), key=lambda lb: (lb.check_id, lb.case_id, lb.model_id))
        self._write_json(self.labels_path, {"version": 1, "labels": [lb.model_dump(exclude_none=True) for lb in ordered]})

    # -- runs ------------------------------------------------------------------------------------

    def run_dir(self, run_id: str) -> Path:
        if not run_id.replace("-", "").replace("T", "").replace("Z", "").isalnum():
            raise WorkspaceError("bad run id")
        return self.runs_dir / run_id

    def list_runs(self) -> list[RunManifest]:
        if not self.runs_dir.exists():
            return []
        manifests = []
        for path in self.runs_dir.glob("*/manifest.json"):
            try:
                manifests.append(RunManifest.model_validate_json(path.read_text(encoding="utf-8")))
            except ValidationError:
                continue
        return sorted(manifests, key=lambda m: m.created_at, reverse=True)

    def load_run(self, run_id: str) -> LoadedRun:
        folder = self.run_dir(run_id)
        try:
            manifest = RunManifest.model_validate_json((folder / "manifest.json").read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise WorkspaceError(f"run not found: {run_id}") from exc
        calls: list[CallRecord] = []
        calls_path = folder / "calls.jsonl"
        if calls_path.exists():
            for line in calls_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    calls.append(CallRecord.model_validate_json(line))
        return LoadedRun(manifest=manifest, calls=calls)

    def write_manifest(self, manifest: RunManifest) -> None:
        folder = self.run_dir(manifest.run_id)
        folder.mkdir(parents=True, exist_ok=True)
        self._write_text(folder / "manifest.json", manifest.model_dump_json(indent=2, exclude_none=True) + "\n")

    def append_call(self, run_id: str, record: CallRecord) -> None:
        with (self.run_dir(run_id) / "calls.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(record.model_dump_json(exclude_none=True) + "\n")

    # -- helpers ---------------------------------------------------------------------------------

    def _write_json(self, path: Path, value: Any) -> None:
        self._write_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")

    @staticmethod
    def _write_text(path: Path, text: str) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8", newline="\n")
        tmp.replace(path)


# -------------------------------------------------------------------------------------------- import


def parse_jsonl(text: str) -> ImportReport:
    cases: list[Case] = []
    errors: list[str] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(Case.model_validate_json(line))
        except ValidationError as exc:
            errors.append(f"line {number}: {_validation_message(exc)}")
    _duplicate_errors(cases, errors)
    return ImportReport(cases=cases, errors=errors)


def _cell(value: str) -> Any:
    """CSV cells are text; JSON literals (true, 12.5, null, [..]) keep their type."""
    stripped = value.strip()
    if stripped == "":
        return None
    if stripped in ("true", "false", "null") or stripped[0] in "[{\"" or _is_number(stripped):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return value
    return value


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return not text.lower() in ("nan", "inf", "-inf", "infinity")


def parse_csv(text: str) -> ImportReport:
    """Columns: id, tags (separated by ;), notes, input.<name>, expected.<name>."""
    reader = csv.DictReader(io.StringIO(text))
    headers = reader.fieldnames or []
    errors: list[str] = []
    if "id" not in headers:
        return ImportReport(cases=[], errors=["the CSV needs an 'id' column"])
    unknown = [h for h in headers if h not in ("id", "tags", "notes") and not h.startswith(("input.", "expected."))]
    if unknown:
        return ImportReport(cases=[], errors=["unknown columns: " + ", ".join(unknown)])
    cases: list[Case] = []
    for number, row in enumerate(reader, start=2):
        payload: dict[str, Any] = {"id": (row.get("id") or "").strip(), "input": {}, "expected": {}}
        if row.get("tags"):
            payload["tags"] = [t.strip() for t in row["tags"].split(";") if t.strip()]
        if row.get("notes"):
            payload["notes"] = row["notes"]
        for header, value in row.items():
            if header.startswith("input."):
                payload["input"][header.removeprefix("input.")] = value or ""
            elif header.startswith("expected."):
                payload["expected"][header.removeprefix("expected.")] = _cell(value or "")
        try:
            cases.append(Case.model_validate(payload))
        except ValidationError as exc:
            errors.append(f"row {number}: {_validation_message(exc)}")
    _duplicate_errors(cases, errors)
    return ImportReport(cases=cases, errors=errors)


def _duplicate_errors(cases: list[Case], errors: list[str]) -> None:
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            errors.append(f"duplicate case id: {case.id}")
        seen.add(case.id)
