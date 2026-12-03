import json
from pathlib import Path

from bonus.sourcing import jd
from bonus.sourcing.models import UNVERIFIED, VERIFIED
from bonus.sourcing.verify import candidate_from_mapping, verify_candidate

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _analysis():
    return jd.analyze((FIXTURES / "jd_senior_python.md").read_text(encoding="utf-8"))


def _candidate(login: str):
    pool = json.loads((FIXTURES / "pool.json").read_text(encoding="utf-8"))
    user = next(user for user in pool["users"] if user["login"] == login)
    return candidate_from_mapping(user)


def test_strong_candidate_must_have_fully_verified():
    verification = verify_candidate(_candidate("orion-python"), _analysis())
    assert verification.must_total == 4
    assert verification.must_verified == 4
    assert verification.must_coverage == 1.0
    assert verification.nice_total == 3
    assert verification.nice_verified == 2  # AWS + portfolio, no React

    python_result = next(
        r for r in verification.requirements if any(item.field == "language" for item in r.evidence)
    )
    assert python_result.status == VERIFIED
    assert any(item.repo == "atlas-api" for item in python_result.evidence)
    for item in python_result.evidence:
        assert item.repo and item.field


def test_unverifiable_intro_requirement_is_reported_separately():
    verification = verify_candidate(_candidate("orion-python"), _analysis())
    analysis = _analysis()
    unverifiable_texts = {
        requirement.text
        for requirement in analysis.requirements
        if requirement.id in verification.unverifiable
    }
    assert any("looking for" in text for text in unverifiable_texts)
    assert verification.must_total == 4  # verifiable must-haves only


def test_missing_evidence_is_unverified_never_negative():
    verification = verify_candidate(_candidate("sam-mobile"), _analysis())
    assert verification.must_verified == 0
    assert only_states(verification) <= {VERIFIED, UNVERIFIED}
    assert all(
        result.status == UNVERIFIED
        for result in verification.requirements
        if result.status != VERIFIED
    )
    assert any("not a negative claim" in line for line in verification.explanation)


def only_states(verification):
    return {result.status for result in verification.requirements}


def test_rank_key_is_explainable_and_deterministic():
    first = verify_candidate(_candidate("orion-python"), _analysis())
    second = verify_candidate(_candidate("orion-python"), _analysis())
    assert first == second
    assert len(first.rank_key) == 6
    assert first.rank_key[0] == 4.0
    assert any("not a hiring score" in line for line in first.explanation)


def test_activity_requirement_uses_pushed_at_window():
    text = (
        "We are hiring a backend engineer to build Python services. The ideal "
        "candidate must be active and maintain a public portfolio of open source "
        "work. You will design and ship reliable systems in a full-time role."
    )
    analysis = jd.analyze(text)
    assert analysis.status == "ok"
    recent = verify_candidate(_candidate("orion-python"), analysis)
    stale = verify_candidate(_candidate("violet-web"), analysis)
    # Violet has at least one stale repo but one recent one, so activity passes;
    # the point is the evidence field is a verifiable API field.
    for verification in (recent, stale):
        for result in verification.requirements:
            for evidence in result.evidence:
                if evidence.field == "pushed_at":
                    assert evidence.repo
