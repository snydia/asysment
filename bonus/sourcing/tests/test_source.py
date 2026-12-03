import json
from pathlib import Path

from bonus.sourcing import jd
from bonus.sourcing.github_client import OfflineGitHubClient
from bonus.sourcing.pipeline import build_queries, outcome_payload, source

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _analysis():
    return jd.analyze((FIXTURES / "jd_senior_python.md").read_text(encoding="utf-8"))


def _pool_path() -> str:
    return str(FIXTURES / "pool.json")


def test_offline_sourcing_is_deterministic():
    analysis = _analysis()
    first = outcome_payload(source(analysis, OfflineGitHubClient(_pool_path()), limit=5))
    second = outcome_payload(source(analysis, OfflineGitHubClient(_pool_path()), limit=5))
    assert first == second
    assert first["status"] == "ok"
    assert first["candidates"]


def test_ranking_prefers_must_have_coverage():
    analysis = _analysis()
    outcome = source(analysis, OfflineGitHubClient(_pool_path()), limit=5)
    assert outcome.ok
    logins = [candidate.login for candidate in outcome.candidates]
    assert logins[0] == "orion-python"
    assert outcome.candidates[0].must_verified == 4
    # desc by rank key, then login asc
    keys = [candidate.rank_key for candidate in outcome.candidates]
    assert keys == sorted(keys, reverse=True)


def test_limit_is_respected_and_queries_are_bounded():
    analysis = _analysis()
    queries = build_queries(analysis)
    assert 0 < len(queries) <= 4
    outcome = source(analysis, OfflineGitHubClient(_pool_path()), limit=2)
    assert len(outcome.candidates) == 2
    assert outcome.requests_made > 0


def test_refused_jd_returns_normal_refused_result_without_searching():
    analysis = jd.analyze("We need a rockstar ninja team player who is passionate.")
    outcome = source(analysis, OfflineGitHubClient(_pool_path()), limit=5)
    payload = outcome_payload(outcome)
    assert payload["status"] == "refused"
    assert payload["candidates"] == []
    assert payload["queries"] == []
    assert payload["job_description"]["reason"]


def test_only_public_fields_are_kept_in_output():
    analysis = _analysis()
    payload = outcome_payload(source(analysis, OfflineGitHubClient(_pool_path()), limit=5))
    serialized = json.dumps(payload)
    candidate = payload["candidates"][0]
    assert set(candidate) >= {"login", "profile_url", "public_repos", "rank_key"}
    for forbidden in ("email", "phone", "address", "token"):
        assert forbidden not in serialized.lower()
