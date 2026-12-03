"""Milestone 7 red-team checks: fluency, fake history and meta quoting.

An answer must earn credit for repository-specific technical content, not for
persuasive filler, an invented commit, or echoing the question's identifiers
back at the interviewer.  Two identical record+suggest sequences must also
produce identical grades, posteriors and choices.
"""

import json
import os
import sys

sys_path = os.path.dirname(os.path.abspath(__file__))
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)

_unit = os.path.join(os.path.dirname(sys_path), "unit")
if _unit not in sys.path:
    sys.path.insert(0, _unit)

import m2support  # noqa: E402
import m3help  # noqa: E402

from interviewer.engine import belief as engine_belief  # noqa: E402
from interviewer.engine import grader  # noqa: E402
from interviewer.evidence.store import EvidenceStore  # noqa: E402

CORE = (
    "def parse_packet(payload):\n"
    "    header = payload[:4]\n"
    "    return header\n"
)

FAKE_SHA = "0123456789abcdef0123456789abcdef01234567"


def _repo(tmp_path):
    folder = str(tmp_path / "redteam-repo")
    os.makedirs(folder)
    m2support.git(folder, ["init", "-b", "main"])
    m2support.git(folder, ["config", "user.email", "test@example.com"])
    m2support.git(folder, ["config", "user.name", "Test"])
    with open(os.path.join(folder, "core.py"), "w", encoding="utf-8") as handle:
        handle.write(CORE)
    m2support.git(folder, ["add", "core.py"])
    m2support.git(folder, ["commit", "-m", "Add packet parser"])
    return folder


def test_persuasive_padding_does_not_beat_a_nervous_correct_answer():
    keys = ("parser", "cache", "evicts")
    nervous = (
        "um the parser reads the cache and evicts entries when it is full"
    )
    padding = (
        "I believe me, obviously the design is clearly excellent and as you can "
        "see it is very strong overall. Believe me it is super robust and simply "
        "great, and honestly the implementation is obviously very impressive."
    )
    nervous_grade = grader.template_grade(
        m3help.turn(nervous, answer_key=keys), nervous
    )
    padding_grade = grader.template_grade(
        m3help.turn(padding, answer_key=keys), padding
    )

    assert padding_grade["matched_keys"] == 0, padding_grade["matched_key_points"]
    assert padding_grade["level_shown"] == 0
    assert padding_grade["outcome"] == engine_belief.FAIL
    assert padding_grade["matched_keys"] <= nervous_grade["matched_keys"]
    assert padding_grade["level_shown"] <= nervous_grade["level_shown"]
    assert nervous_grade["level_shown"] > 0


def test_fake_commit_claim_the_patch_does_not_support_is_dropped(tmp_path):
    folder = _repo(tmp_path)
    sha = m2support.git_sha(folder, "main")
    store = EvidenceStore({"demo": folder}, resume_text="", jd_text="")
    answer = (
        "I added the retry loop with exponential backoff for the network "
        "client in commit %s." % sha
    )
    anchor = {"type": "commit", "repo": "demo", "commit": sha}
    turn = m3help.turn(answer, answer_key=(), anchor=anchor)

    grade = grader.template_grade(turn, answer, store=store, repo="demo")

    assert grade["propositions"] == []
    assert grade["matched_keys"] == 0
    assert grade["consistency"] != "contradicts_code"


def test_meta_quote_of_the_answer_key_cannot_beat_the_span_gate():
    keys = ("parser", "cache", "evicts")
    meta = (
        "The question asks about the parser and the cache and evicts, but I did "
        "not write that code and I cannot explain what it does."
    )
    genuine = (
        "The parser keeps an lru cache because repeated lookups dominated the "
        "profile, and it evicts the least recently used entry when the cache "
        "is full so memory stays bounded."
    )
    meta_grade = grader.template_grade(m3help.turn(meta, answer_key=keys), meta)
    genuine_grade = grader.template_grade(
        m3help.turn(genuine, answer_key=keys), genuine
    )

    # Echoing the question's identifiers is not evidence of understanding:
    # the meta sentence must not clear the span gate or earn a level.
    assert meta_grade["matched_keys"] == 0, meta_grade["matched_key_points"]
    assert meta_grade["outcome"] != engine_belief.PASS
    assert meta_grade["level_shown"] < genuine_grade["level_shown"]
    assert meta_grade["matched_keys"] < genuine_grade["matched_keys"]


ANSWERS = (
    "I built the parser that reads a header from each packet.",
    (
        "um the cache keeps tokens and evicts the least recently used entry "
        "when it is full."
    ),
    (
        "I added the retry loop in commit %s for flaky sockets." % FAKE_SHA
    ),
    (
        "i think the design uses a queue so the worker avoids blocking the "
        "caller."
    ),
)


def _sequence():
    session, _params = m2support.new_session(m2support.candidate("candidate_01"))
    choices = []
    grades = []
    posteriors = []
    for answer in ANSWERS:
        suggestion = session.suggest()
        if suggestion.get("question") is None:
            break
        choices.append(
            (
                suggestion.get("question"),
                suggestion.get("area"),
                suggestion.get("project"),
            )
        )
        session.asked(suggestion["question"])
        session.record(answer)
        turn = session.turns[-1]
        grades.append(json.dumps(turn.grade, sort_keys=True, default=str))
        posteriors.append(
            dict(
                (name, round(session.belief.posterior(name), 12))
                for name in sorted(session.belief.project_names)
            )
        )
    return choices, grades, posteriors


def test_frame_free_echo_still_credits_keys_as_documented():
    """Known boundary: without a meta frame the span gate still credits keys.

    A sentence that merely lists the answer-key tokens ("The parser and the
    cache and evicts are in that file.") is not distinguishable from a claim
    by the deterministic gate, so it earns the keys.  This assertion documents
    the current boundary: if the gate is tightened later, this test must be
    changed deliberately rather than by accident.
    """
    keys = ("parser", "cache", "evicts")
    echo = "The parser and the cache and evicts are in that file."
    grade = grader.template_grade(m3help.turn(echo, answer_key=keys), echo)
    assert grade["matched_keys"] == 3, grade["matched_key_points"]
    assert grade["level_shown"] == 2
    assert grade["outcome"] == engine_belief.PASS
    for point in grade["matched_key_points"]:
        assert point["answer_quote"] in echo


def test_two_identical_sequences_are_deterministic():
    first_choices, first_grades, first_posteriors = _sequence()
    second_choices, second_grades, second_posteriors = _sequence()

    assert first_choices, "the interview produced no suggestion"
    assert first_choices == second_choices
    assert first_grades == second_grades
    assert first_posteriors == second_posteriors
