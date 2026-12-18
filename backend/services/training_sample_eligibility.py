"""Eligibility gate for research fits and the learning cache.

A missing eligibility field stays eligible. An explicit rejection, or an outcome
revision that is not the current revision, never enters a fit.
"""

from __future__ import annotations

from typing import Any


def sample_is_fit_eligible(row: dict[str, Any]) -> bool:
    if row.get("eligible") is False:
        return False
    status = str(row.get("eligibility") or "").strip().lower()
    if status in {"ineligible", "blocked", "excluded"}:
        return False
    revision = row.get("outcome_revision")
    current = row.get("outcome_revision_current")
    return not (revision is not None and current is not None and revision != current)
