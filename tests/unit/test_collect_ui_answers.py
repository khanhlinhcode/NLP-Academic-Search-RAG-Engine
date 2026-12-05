from scripts.collect_ui_answers import pending_ids


def test_resume_skips_recorded_cases_but_retries_failed_visits():
    records = [
        {"id": "answered", "verdict": "Answer ready"},
        {"id": "failed", "harness_error": "TimeoutError: page"},
        {"id": "retried", "harness_error": "TimeoutError: page"},
        {"id": "retried", "verdict": "Answer withheld"},
    ]

    assert pending_ids(["answered", "failed", "retried", "new"], records) == ["failed", "new"]
