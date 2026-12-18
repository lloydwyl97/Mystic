from backend.services.training_sample_eligibility import sample_is_fit_eligible


def test_fit_keeps_current_eligible_rows_and_drops_stale_or_blocked_ones():
    assert sample_is_fit_eligible({"id": 1}) is True
    assert sample_is_fit_eligible({"eligible": False}) is False
    assert sample_is_fit_eligible({"eligibility": "blocked"}) is False
    assert sample_is_fit_eligible({"outcome_revision": 1, "outcome_revision_current": 2}) is False
    assert sample_is_fit_eligible({"outcome_revision": 2, "outcome_revision_current": 2}) is True
