import html
import json
import re
import time

import pytest
from fastapi.testclient import TestClient

from model_fit.web.app import _price, create_app

from conftest import FakeProvider, make_workspace


@pytest.fixture
def client(workspace):
    app = create_app(workspace, provider_factory=lambda config: FakeProvider())
    with TestClient(app) as c:
        yield c


def start_and_wait(client) -> str:
    form = {"model_big": "1", "model_small": "1", "repetitions": "2", "use_cache": "1", "judge_enabled": "1", "budget": "5"}
    response = client.post("/runs", data=form, follow_redirects=False)
    assert response.status_code == 303, response.text
    run_id = re.search(r"/runs/([^/]+)/live", response.headers["location"]).group(1)
    for _ in range(100):
        progress = client.get(f"/runs/{run_id}/progress")
        if progress.headers.get("HX-Redirect"):
            return run_id
        time.sleep(0.05)
    raise AssertionError("run did not finish")


def test_pages_render_before_any_run(client):
    for path in ("/", "/task", "/cases", "/models", "/runs", "/runs/new"):
        response = client.get(path)
        assert response.status_code == 200, path
    assert "Start the first run" in client.get("/").text


def test_estimate_counts_calls(client):
    response = client.post("/runs/estimate", data={"model_big": "1", "repetitions": "2", "judge_enabled": "1"})
    assert response.status_code == 200
    assert "Total" in response.text and ">6<" in response.text


def test_full_run_through_the_ui(client):
    run_id = start_and_wait(client)
    results = client.get(f"/runs/{run_id}")
    assert results.status_code == 200
    assert "Top of the Nice List" in results.text and "Small" in results.text and "<svg" in results.text
    case = client.get(f"/runs/{run_id}/cases/c1")
    assert case.status_code == 200 and "Repetition 2" in case.text
    judge = client.get(f"/runs/{run_id}/judge?filter=all")
    assert judge.status_code == 200 and "Advisory" in judge.text
    export = client.get(f"/runs/{run_id}/export")
    assert export.status_code == 200 and "Model decision" in export.text
    saved = client.post(f"/runs/{run_id}/gate", follow_redirects=False)
    assert saved.status_code == 303
    assert "Approved" in client.get(f"/runs/{run_id}/export?saved=1").text
    assert client.get(f"/runs/{run_id}/decision.md").text.startswith("# Model decision")


def test_labels_are_saved_from_the_case_page(client, workspace):
    run_id = start_and_wait(client)
    page = client.get(f"/runs/{run_id}/cases/c1").text
    target = re.search(r'name="target" value="([0-9a-f]{64})"', page).group(1)
    response = client.post("/labels", data={"target": target, "check_id": "reply_quality", "case_id": "c1", "model_id": "big",
                                            "verdict": "nice", "judge_verdict": "nice"})
    assert response.status_code == 200 and "Agrees with the judge" in response.text
    assert workspace.load_labels()[target].verdict == "nice"


def test_plain_mode_changes_the_words(client):
    run_id = start_and_wait(client)
    client.post("/theme", headers={"referer": f"http://testserver/runs/{run_id}"}, follow_redirects=False)
    client.cookies.set("modelfit_theme", "plain")
    text = client.get(f"/runs/{run_id}").text
    assert "Recommended" in text and "Top of the Nice List" not in text


def test_cross_site_post_is_refused(client):
    response = client.post("/runs", data={"model_small": "1"}, headers={"origin": "https://evil.example"})
    assert response.status_code == 403
    response = client.post("/runs", data={"model_small": "1"}, headers={"sec-fetch-site": "cross-site"})
    assert response.status_code == 403


def test_unknown_host_is_refused(client):
    assert client.get("/", headers={"host": "attacker.example"}).status_code == 403


def test_run_with_no_models_returns_to_the_form(client):
    response = client.post("/runs", data={"repetitions": "1"}, follow_redirects=False)
    assert response.status_code == 303 and "error=" in response.headers["location"]


def test_cases_page_shows_every_input_in_full(tmp_path):
    long_email = "Hello,\n\n" + "I bought a jumper on 20 December and it is too small. " * 6 + "\n\nThanks,\nSam"
    order = {"order_id": "A-1001", "items": [{"sku": "JUMPER-M", "qty": 1}], "delivered": "2026-12-20"}
    cases = [{"id": "long", "input": {"text": long_email, "order": json.dumps(order)}, "expected": {"label": "other", "amount": None}}]
    workspace = make_workspace(tmp_path / "ws", cases=cases)
    app = create_app(workspace, provider_factory=lambda config: FakeProvider())
    with TestClient(app) as c:
        page = c.get("/cases").text
    text = html.unescape(page)
    # The whole email is on the page with its line breaks, not cut to a preview.
    assert long_email.strip() in text
    # JSON input is shown complete and pretty-printed.
    assert json.dumps(order, indent=2) in text
    assert 'class="clip"' not in page


def test_judge_page_shows_context_and_hides_the_judge_until_labelled(tmp_path):
    workspace = make_workspace(tmp_path / "ws")
    app = create_app(workspace, provider_factory=lambda config: FakeProvider(judge_verdict="naughty"))
    with TestClient(app) as c:
        run_id = start_and_wait(c)
        page = c.get(f"/runs/{run_id}/judge").text
        # The labeller sees what the judge saw: the customer's input, the correct decision and the policy.
        assert "refund 10" in page and "Correct decision" in page and "The instructions the model followed" in page
        # The judge's verdict is not shown before a label is given, so it cannot sway the labeller.
        assert "judge-reveal" not in page and ">Rude.<" not in page
        target = re.search(r'name="target" value="([0-9a-f]{64})"', page).group(1)
        reason = re.search(r'name="judge_reason" value="([^"]*)"', page).group(1)
        response = c.post("/labels", data={"target": target, "check_id": "reply_quality", "case_id": "c1", "model_id": "big",
                                           "verdict": "nice", "judge_verdict": "naughty", "judge_reason": reason})
    assert "Disagrees with the judge" in response.text and "Rude." in response.text


def test_list_prices_keep_every_digit():
    assert [_price(v) for v in (10, 0.5, 0.075, 0.01, 4.5)] == ["$10.00", "$0.50", "$0.075", "$0.01", "$4.50"]


def test_plain_mode_has_no_christmas_words_and_an_unsaved_gate_is_not_a_failure(client):
    run_id = start_and_wait(client)
    client.post("/theme")
    paths = ["/", "/task", "/cases", "/models", "/runs", "/runs/new", f"/runs/{run_id}", f"/runs/{run_id}/judge", f"/runs/{run_id}/cases/c1"]
    for path in paths:
        text = re.sub(r"<[^>]+>", " ", client.get(path).text)
        assert not re.search(r"\b(Nice|Naughty|Elf|Snowed)\b", text, re.I), path
    assert "Not approved" not in client.get(f"/runs/{run_id}/export").text


def test_judge_page_filters_by_your_labels(client):
    run_id = start_and_wait(client)
    url = f"/runs/{run_id}/judge"
    targets = lambda name: set(re.findall(r'name="target" value="([0-9a-f]{64})"', client.get(f"{url}?filter={name}").text))
    everything = targets("all")
    assert targets("labelled") == set() and targets("unlabelled") == everything
    target = sorted(everything)[0]
    client.post("/labels", data={"target": target, "check_id": "reply_quality", "case_id": "c1", "model_id": "big", "verdict": "nice"})
    assert targets("labelled") == {target}
    assert targets("unlabelled") == everything - {target} and targets("all") == everything


def test_christmas_artwork_is_decoration_and_absent_in_plain_mode(client):
    run_id = start_and_wait(client)
    paths = ["/", "/task", "/cases", "/models", "/runs", "/runs/new", f"/runs/{run_id}", f"/runs/{run_id}/judge",
             f"/runs/{run_id}/export", f"/runs/{run_id}/cases/c1"]
    for path in paths:
        blocks = re.findall(r'<div class="festive[^>]*>', client.get(path).text)
        assert blocks and all('aria-hidden="true"' in block for block in blocks), path
    client.post("/theme")
    for path in paths:
        assert 'class="festive' not in client.get(path).text, path
