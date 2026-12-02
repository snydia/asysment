"""Calibrated report (DESIGN section 6).

The report is deterministic: it reads the recorded turns and the belief state,
picks a verdict per project with the DESIGN 6.1 ladder, derives skill and job
fit levels from evidence-paired turns, and emits the heuristic table.  No model
is used.
"""

from .report import build_report
from .jobfit import job_fit
from .skills import skill_levels
from .verdict import overall_verdict, project_verdict

__all__ = (
    "build_report",
    "job_fit",
    "overall_verdict",
    "project_verdict",
    "skill_levels",
)
