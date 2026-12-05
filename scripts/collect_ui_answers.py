"""Collect full answers for the cloud review sample through the deployed Streamlit UI.

Run from the repository root; rerun the same command to resume:

    uv run --no-project --with playwright python scripts/collect_ui_answers.py
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Running this file directly puts scripts/ on sys.path, not the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.smoke_live_ui import CHECK_PREFIXES, VERDICTS, open_app

QUESTIONS = Path("benchmarks/rag/cloud_candidates_v1.json")
OUTPUT = Path("reports/experiments/cloud_answer_review_20261206/observations.json")
ID_PREFIX = "cloud-candidate-"
DEFAULT_IDS = [
    f"{ID_PREFIX}{kind}-{number:03d}"
    for kind, count in (("a", 18), ("u", 6), ("x", 6))
    for number in range(1, count + 1)
]
SOURCES_JS = """items => items.map(item => ({
    index: item.querySelector('.source-index').textContent.trim(),
    id: item.querySelector('.source-meta').innerText.split('\\n')[1]?.split(' · ').pop(),
    title: item.querySelector('.source-title').textContent,
    url: item.querySelector('a')?.href ?? null,
    cited: item.classList.contains('is-cited'),
}))"""


def pending_ids(ids: list[str], records: list[dict[str, Any]]) -> list[str]:
    """Ids still to ask: a failed visit is retried, any other record is final."""
    done = {record["id"] for record in records if not record.get("harness_error")}
    return [case_id for case_id in ids if case_id not in done]


def collect(browser: Any, question: str) -> dict[str, Any]:
    page, app = open_app(browser)
    try:
        app.get_by_text("Ask", exact=True).first.click()
        box = app.get_by_role("textbox", name="Ask the literature")
        box.fill(question)
        box.press("Tab")
        page.wait_for_timeout(1_000)
        app.get_by_role("button", name="Ask", exact=True).click()
        for _ in range(90):
            page.wait_for_timeout(2_000)
            lines = app.inner_text("body").splitlines()
            if any(verdict in lines for verdict in VERDICTS):
                break
            # A stage can also read "Failed"; only a failed request shows an error box.
            if ("Failed" in lines or "Interrupted" in lines) and app.locator(
                '[data-testid="stAlertContentError"]'
            ).count():
                break
        page.wait_for_timeout(3_000)
        lines = app.inner_text("body").splitlines()
        verdict = next((v for v in (*VERDICTS, "Failed", "Interrupted") if v in lines), "timeout")
        sheet = app.locator(".st-key-answer_sheet")
        # The final answer exists only once the saved view replaces the "validation pending" one.
        label = " ".join(sheet.locator(".answer-label").all_text_contents())
        answer = (
            sheet.locator('[data-testid="stMarkdownContainer"]').last.inner_text()
            if "grounded" in label
            else ""
        )
        rail = app.locator(".st-key-evidence_rail")
        result = {
            "verdict": verdict,
            "detail": lines[lines.index(verdict) + 1] if verdict in VERDICTS else "",
            "alerts": [
                text.strip() for text in app.locator('[data-testid="stAlert"]').all_inner_texts()
            ],
            "answer": answer,
            "sources": rail.locator(".source-item").evaluate_all(SOURCES_JS),
            "checks": [line for line in lines if line.startswith(CHECK_PREFIXES)],
            "timing": " ".join(rail.locator(".ledger-timing span").all_inner_texts()),
        }
        if verdict == "timeout":
            result["harness_error"] = "No final verdict before the timeout"
        return result
    finally:
        page.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", help="comma-separated ids, e.g. a-001,u-002 (default: the 30)")
    parser.add_argument("--pause", type=float, default=35.0, help="seconds between Ask calls")
    args = parser.parse_args()

    cases = json.loads(QUESTIONS.read_text())["cases"]
    questions = {case["id"]: case["question"] for case in cases}
    ids = (
        [ID_PREFIX + item.strip().removeprefix(ID_PREFIX) for item in args.ids.split(",")]
        if args.ids
        else DEFAULT_IDS
    )
    if unknown := [case_id for case_id in ids if case_id not in questions]:
        parser.error(f"unknown ids: {', '.join(unknown)}")
    records = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else []
    todo = pending_ids(ids, records)
    print(f"{len(todo)} of {len(ids)} cases to ask", flush=True)
    if not todo:
        return

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    playwright = importlib.import_module("playwright.sync_api")
    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
        for position, case_id in enumerate(todo):
            if position:
                time.sleep(args.pause)
            record: dict[str, Any] = {"id": case_id, "question": questions[case_id]}
            record["utc"] = datetime.now(UTC).isoformat(timespec="seconds")
            started = time.time()
            try:
                record.update(collect(browser, questions[case_id]))
            except Exception as exc:  # record the failed visit and keep measuring
                record["harness_error"] = f"{type(exc).__name__}: {exc}"[:300]
            record["wall_seconds"] = round(time.time() - started, 1)
            records.append(record)
            partial = OUTPUT.with_suffix(".tmp")  # an interrupted write must not lose records
            partial.write_text(json.dumps(records, ensure_ascii=False, indent=1) + "\n")
            partial.replace(OUTPUT)
            print(json.dumps(record, ensure_ascii=False), flush=True)
        browser.close()


if __name__ == "__main__":
    main()
