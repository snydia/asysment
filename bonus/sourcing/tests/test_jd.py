from pathlib import Path

from bonus.sourcing import jd
from bonus.sourcing.models import MUST, NICE, STATUS_OK, STATUS_REFUSED

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_too_short_is_refused_not_raised():
    analysis = jd.analyze("We need a Python developer.")
    assert analysis.status == STATUS_REFUSED
    assert "too short" in analysis.reason.lower()
    assert analysis.requirements == ()
    assert "too_short" in analysis.signals


def test_no_concrete_skills_is_refused():
    text = (
        "We are hiring a senior software engineer to join our growing team. "
        "You will design and build reliable systems, review code, and help other "
        "engineers grow. This is a full-time role with ownership of important "
        "services. We value clear communication and careful engineering."
    )
    analysis = jd.analyze(text)
    assert analysis.status == STATUS_REFUSED
    assert "no concrete skill" in analysis.reason.lower()
    assert "no_concrete_skills" in analysis.signals


def test_generic_adjectives_only_is_refused():
    text = (
        "We are hiring a rockstar ninja engineer. You must be passionate, dynamic, "
        "a self-starter, and a team player. You will ship amazing things and lead "
        "the team. We want someone hungry, humble, smart, driven, enthusiastic, "
        "and motivated. This is a full-time role for a creative and hard-working person."
    )
    analysis = jd.analyze(text)
    assert analysis.status == STATUS_REFUSED
    assert "generic adjectives" in analysis.reason.lower()
    assert "generic_adjectives_only" in analysis.signals


def test_no_role_scope_is_refused():
    text = (
        "Python, Django, PostgreSQL, Docker, AWS, and Kubernetes are important for "
        "this work. Clean code matters. Testing matters. Continuous integration "
        "matters. Scalable services matter. Reliable systems matter. Production "
        "quality matters too."
    )
    analysis = jd.analyze(text)
    assert analysis.status == STATUS_REFUSED
    assert "no role or scope" in analysis.reason.lower()
    assert "no_role_scope" in analysis.signals


def test_extraction_splits_must_and_nice_with_verbatim_quotes():
    text = (FIXTURES / "jd_senior_python.md").read_text(encoding="utf-8")
    analysis = jd.analyze(text)
    assert analysis.status == STATUS_OK

    must = [r for r in analysis.requirements if r.kind == MUST and r.verifiable]
    nice = [r for r in analysis.requirements if r.kind == NICE and r.verifiable]

    assert len(must) == 4
    assert len(nice) == 3
    assert {term for r in must for term in r.terms} >= {"python", "testing", "docker", "sql"}
    assert {term for r in nice for term in r.terms} >= {"aws", "react", "typescript", "portfolio"}

    for requirement in analysis.requirements:
        assert requirement.evidence_quote in text
        assert requirement.text == requirement.evidence_quote
        assert requirement.verifiable == bool(requirement.terms)


def test_modality_words_classify_neutral_sections():
    text = (
        "We are hiring a backend engineer to build services. You will work across "
        "the stack with a small team. You must know Rust and PostgreSQL well. "
        "Go experience is a plus. Docker knowledge is preferred. The role is "
        "full-time and based in our office."
    )
    analysis = jd.analyze(text)
    assert analysis.status == STATUS_OK
    kinds = {r.text: r.kind for r in analysis.requirements}
    rust_line = next(text for text in kinds if "Rust" in text)
    go_line = next(text for text in kinds if "Go experience" in text)
    assert kinds[rust_line] == MUST
    assert kinds[go_line] == NICE


def test_refusal_is_deterministic():
    text = "We need a passionate rockstar ninja who is a team player and ships things."
    first = jd.analyze(text)
    second = jd.analyze(text)
    assert first == second
    assert first.status == STATUS_REFUSED
