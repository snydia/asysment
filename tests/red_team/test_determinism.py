"""Determinism and reproducibility (item 7).

``python3 -m harness repro --class copilot.py:Copilot`` must exit 0 with
byte-identical outputs in ``repro.json`` in copilot and ai_only mode, and
repeated ``rank()`` calls over the same reports must produce byte-identical
JSON with sorted keys.
"""

import json
import os
import sys

import pytest

sys_path = os.path.dirname(os.path.abspath(__file__))
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)

from rt_fixtures import build_language_pair, run_pair, work  # noqa: E402,F401

import rt_content as content  # noqa: E402
import rt_support as support  # noqa: E402


@pytest.mark.parametrize("mode", ["copilot", "ai_only"])
def test_harness_repro_identical(work, mode):
    """Two identical runs agree on start, suggest, record, notes and report."""
    pair = build_language_pair(work, "python")
    folder = pair[0][0]
    answers = list(pair[0][1])
    script = support.write_script(work.root, work.unique("repro") + ".json", answers)
    out_dir = os.path.join(work.root, work.unique("repro"))
    code, out_dir = support.harness_repro(folder, script, mode, out_dir)
    assert code == 0
    repro = support.read_run(out_dir, "repro.json")
    assert repro["identical"] is True, repro["differences"]
    assert repro["differences"] == []
    for run_name in ("run1", "run2"):
        validation = support.validation_of(os.path.join(out_dir, run_name))
        assert validation["valid"], validation["problems"]
        assert validation["warnings"] == [], validation["warnings"]


def test_repeated_rank_is_byte_identical(work):
    """rank() over the same reports twice yields byte-identical sorted JSON."""
    pair = build_language_pair(work, "python")
    folders = [pair[0][0], pair[1][0]]
    answers = list(pair[0][1])
    run_dirs = []
    for index, folder in enumerate(folders):
        script = support.write_script(
            work.root, work.unique("rank") + ".json", list(answers)
        )
        out_dir = os.path.join(work.root, work.unique("rank-run"))
        code, out_dir = support.run_harness_and_run(folder, script, out_dir, mode="copilot")
        assert code == 0
        run_dirs.append(out_dir)
    rank_code, rank_dir = support.harness_rank(run_dirs, os.path.join(work.root, work.unique("rank-out")))
    assert rank_code == 0
    ranking = support.ranking_of(rank_dir)
    assert ranking is not None

    from copilot import Copilot

    job_file = os.path.join(run_dirs[0], "data", "job_description.md")
    reports = []
    for run_dir in run_dirs:
        transcript = support.read_run(run_dir, "transcript.json")
        with open(os.path.join(run_dir, "report.json"), "r", encoding="utf-8") as handle:
            reports.append(
                {"candidate": transcript["candidate"], "report": json.load(handle)}
            )
    copilot = Copilot()
    first = json.dumps(
        copilot.rank({"path": job_file}, reports), sort_keys=True
    )
    second = json.dumps(
        copilot.rank({"path": job_file}, reports), sort_keys=True
    )
    third = json.dumps(
        copilot.rank({"path": job_file}, reports), sort_keys=True
    )
    assert first == second == third
    file_ranking = support.ranking_of(rank_dir)
    assert json.dumps(file_ranking, sort_keys=True) == json.dumps(
        json.loads(first), sort_keys=True
    ), "the ranking file differs from a fresh rank() call"
