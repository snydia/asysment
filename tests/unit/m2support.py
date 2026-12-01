"""Shared helpers for the Milestone 2 unit suite.

Everything is cached per process so the real candidate bundles are cloned once.
``materialize`` mirrors ``harness.candidate.prepare_run_folder`` exactly: it
copies the resume, the job description and the build results into a temporary
run folder and clones every bundle into ``<run>/data/repos/<name>``.  Tests then
use the same ``start`` parameters the harness produces.
"""

import atexit
import os
import shutil
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harness.candidate import load_candidate, prepare_run_folder, start_params  # noqa: E402
from harness.gitutil import git_env  # noqa: E402

_TEMPDIRS = []
_MATERIALIZED = {}
_CLONES = {}


def _tempdir(prefix):
    path = tempfile.mkdtemp(prefix=prefix)
    _TEMPDIRS.append(path)
    return path


def _cleanup():
    for path in _TEMPDIRS:
        shutil.rmtree(path, ignore_errors=True)


atexit.register(_cleanup)


def fixture(name):
    """Absolute path of one folder under ``tests/fixtures``."""
    return os.path.join(ROOT, "tests", "fixtures", name)


def candidate(name):
    """Absolute path of one starter-kit candidate folder."""
    return os.path.join(ROOT, "candidates", name)


def materialize(folder, mode="copilot"):
    """Return ``(run_dir, start_params_dict)`` for a candidate folder."""
    key = (os.path.abspath(folder), mode)
    if key not in _MATERIALIZED:
        run_dir = _tempdir("m2-unit-run-")
        cand = load_candidate(os.path.abspath(folder))
        data, _reference = prepare_run_folder(cand, run_dir)
        params = start_params(cand, data, mode)
        _MATERIALIZED[key] = (run_dir, params)
    return _MATERIALIZED[key]


def new_session(folder, mode="copilot", start=True):
    """Return ``(Session, params)``; ``start`` runs the pipeline by default."""
    from interviewer.api import Session

    _run_dir, params = materialize(folder, mode)
    session = Session()
    if start:
        session.start(
            params["resume"],
            params["repos"],
            params["job_description"],
            params["build_results"],
            params["mode"],
        )
    return session, params


def clone_repo(folder, repo_name):
    """Clone one candidate bundle into a temporary directory and return its path."""
    key = (os.path.abspath(folder), repo_name)
    if key in _CLONES:
        return _CLONES[key]
    bundle = os.path.join(os.path.abspath(folder), "repos", repo_name + ".bundle")
    destination = os.path.join(_tempdir("m2-unit-clone-"), repo_name)
    done = subprocess.run(
        ["git", "clone", "--quiet", "--template=", bundle, destination],
        env=git_env(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError("git clone failed: %s" % done.stderr.decode("utf-8", "replace"))
    _CLONES[key] = destination
    return destination


def git(path, args, input_bytes=None):
    """Run git in ``path`` and return the completed process."""
    return subprocess.run(
        ["git", "-C", path] + list(args),
        env=git_env(),
        input=input_bytes,
        stdin=None if input_bytes is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def git_sha(path, revision="main"):
    return git(path, ["rev-parse", revision]).stdout.decode("ascii").strip()


def commit_not_on_main(path):
    """Create a commit object that is not an ancestor of ``main`` and return its SHA."""
    tree = git_sha(path, "main^{tree}")
    done = git(path, ["commit-tree", tree, "-p", "main"], input_bytes=b"side\n")
    return done.stdout.decode("ascii").strip()
