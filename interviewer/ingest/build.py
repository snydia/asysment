"""Build and run signal loading.

The status is copied from the harness (``build_exit_code == 0`` means success),
never inferred.  A failed build has ``run_output_path`` set to ``None``; the file
must not be touched in that case.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class BuildSignal(object):
    repo: str
    status: str
    build_exit_code: object
    run_exit_code: object
    environment: str
    build_command: str
    build_log_path: str
    run_output_path: object
    log_text: str
    run_output_text: str

    def to_json(self):
        return {
            "repo": self.repo,
            "status": self.status,
            "build_exit_code": self.build_exit_code,
            "run_exit_code": self.run_exit_code,
        }


def _read_if_present(path):
    if not path:
        return ""
    try:
        with open(path, "rb") as handle:
            return handle.read().decode("utf-8", "replace")
    except OSError:
        return ""


def load_build(entry):
    repo = entry.get("repo") if isinstance(entry, dict) else None
    repo = repo if isinstance(repo, str) else ""
    exit_code = entry.get("build_exit_code") if isinstance(entry, dict) else None
    status = "success" if exit_code == 0 else "failure"
    log_path = entry.get("build_log_path") if isinstance(entry, dict) else None
    run_path = entry.get("run_output_path") if isinstance(entry, dict) else None
    log_text = _read_if_present(log_path)
    # The failed-build fixture passes None here.  Reading must be skipped, not
    # attempted on a missing path.
    run_text = _read_if_present(run_path) if run_path is not None else ""
    return BuildSignal(
        repo=repo,
        status=status,
        build_exit_code=exit_code,
        run_exit_code=entry.get("run_exit_code") if isinstance(entry, dict) else None,
        environment=(entry.get("environment") or "") if isinstance(entry, dict) else "",
        build_command=(entry.get("build_command") or "") if isinstance(entry, dict) else "",
        build_log_path=log_path or "",
        run_output_path=run_path,
        log_text=log_text,
        run_output_text=run_text,
    )
