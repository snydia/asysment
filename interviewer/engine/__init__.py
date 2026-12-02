"""Adaptive interview engine (DESIGN section 5).

The package is deterministic: belief updates, expected information gain and
the template grader use registry constants and declared orderings only.  The
language model may label a grade, but code derives every verdict and level.
"""

from .state import InterviewState, QuestionCandidate, TurnRecord

__all__ = ["InterviewState", "QuestionCandidate", "TurnRecord"]
