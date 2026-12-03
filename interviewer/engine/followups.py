"""Concrete, code-anchored follow-up questions (DESIGN 5.5).

``record`` always answers with a follow-up that names the anchored file and
line range when the answer was empty, looked like a placeholder, or missed the
anchored code.  A passing answer is the only case with ``follow_up: null``.
"""

from ..util.text import complete_sentences, is_placeholder_answer, normalize_ws
from ..report.requirement_evidence import explain


def _location(anchor):
    """``'(label, path, start, end)'`` for a code or commit anchor."""
    if not isinstance(anchor, dict):
        return "", None, None, None
    kind = anchor.get("type")
    if kind == "code":
        path = anchor.get("path") or ""
        start = anchor.get("start_line")
        end = anchor.get("end_line")
        if not path or not isinstance(start, int) or not isinstance(end, int):
            return "", None, None, None
        return "`%s` lines %d-%d" % (path, start, end), path, start, end
    if kind == "commit":
        sha = anchor.get("commit") or ""
        if not isinstance(sha, str) or not sha:
            return "", None, None, None
        return "commit `%s`" % sha[:7], None, None, None
    return "", None, None, None


def anchored_follow_up(turn, grade=None):
    """One sentence that names the anchored path and line range."""
    grade = grade if isinstance(grade, dict) else (getattr(turn, "grade", None) or {})
    answer = getattr(turn, "answer", "") or ""
    location, path, start, end = _location(getattr(turn, "anchor", None))
    if location:
        if not answer.strip():
            text = (
                "You did not answer. Read %s and tell me what it does when its "
                "input is empty or malformed." % location
            )
        elif is_placeholder_answer(answer):
            text = (
                "That looked like a placeholder rather than your own words. "
                "What does %s actually do, step by step?" % location
            )
        else:
            text = (
                "Your answer did not mention %s. Which branch in that range "
                "would you change first, and why?" % location
            )
    elif path:
        text = (
            "Which line in `%s` implements that behaviour, and what happens "
            "when the input is wrong?" % path
        )
    else:
        text = (
            "Which file of the project contains that work, and what does that "
            "part do when the input is empty?"
        )
    return complete_sentences(normalize_ws(text))


def requirement_follow_up(requirement):
    """One line naming what would substantiate an unattached requirement."""
    return complete_sentences(
        "Which part of your work shows this requirement? %s" % explain(requirement)
    )
