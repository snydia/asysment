#!/usr/bin/env python3
"""Latency and memory profiler (DESIGN sections 8.3 and 8.4).

Three measurements are recorded:

1. the T4 smoke gate (``scripts/t4_smoke_gate.py``) as a subprocess;
2. one full ten-turn interview per candidate through the harness API
   (``start``, ``suggest``, ``asked``, ``record``, ``notes``, ``report``);
3. ``rank`` over the finished reports of those interviews.

Per-call wall-clock time, total time, process peak RSS (``VmHWM``) and peak
GPU memory (``nvidia-smi`` polling, or ``pynvml`` when available) are written
to ``latency_report.md`` and ``latency_report.json``.

On a host without ``llama_cpp`` or a GPU the interview runs with the
deterministic ``template`` backend.  The report then labels the numbers as a
CPU/template measurement, never as a T4 measurement, and still exits 0.

The T4 numbers recorded by the user in ``doc/DESIGN.md`` section 8.3 are
reproduced in a separate, clearly labelled table.  They are not this host's
output.
"""

import argparse
import contextlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from harness import limits  # noqa: E402
from harness.runner import rank as harness_rank  # noqa: E402
from harness.runner import run_interview  # noqa: E402
from harness.systems import ClassSystem  # noqa: E402

DEFAULT_SCRIPT = os.path.join(REPO, "tests", "scripts", "ten_questions.json")
DEFAULT_JOB = os.path.join(REPO, "ranking", "job_description.md")
DEFAULT_CANDIDATES = (
    os.path.join(REPO, "candidates", "candidate_01"),
    os.path.join(REPO, "candidates", "candidate_02"),
)
GATE = os.path.join(REPO, "scripts", "t4_smoke_gate.py")

GATE_LIMITS = {
    "load_seconds": 35.0,
    "prefill_tokens_per_second": 800.0,
    "decode_tokens_per_second": 25.0,
    "peak_vram_gib": 9.5,
    "identical_greedy": 1,
    "prefix_reuse_ratio": 0.5,
}

# Recorded by the user on a Kaggle T4 host; copied from doc/DESIGN.md 8.3.
# These are NOT measured by this script.
T4_USER_SUPPLIED = (
    ("load_seconds", "2.066 s", "<= 35 s", "pass"),
    ("prefill_tokens_per_second", "938.9 tok/s", ">= 800 tok/s", "pass"),
    ("decode_tokens_per_second", "34.07 tok/s", ">= 25 tok/s", "pass"),
    ("peak_vram_gib", "7.065 GiB", "<= 9.5 GiB", "pass"),
    ("identical_greedy", "0/1", "1/1", "fail"),
    ("prefix_reuse_ratio", "1.009", "<= 0.5", "fail"),
)


# -- memory sampling -------------------------------------------------------

def peak_rss_mib():
    """Process high-water RSS in MiB: ``VmHWM`` first, then ``ru_maxrss``."""
    try:
        with open("/proc/self/status", "r", encoding="ascii", errors="replace") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    try:
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    except Exception:
        return None


def _nvidia_smi_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except Exception:
        return None
    values = []
    for line in out.decode("ascii", "replace").splitlines():
        try:
            values.append(float(line.strip()))
        except ValueError:
            continue
    return max(values) if values else None


def _pynvml_reader():
    try:
        import pynvml
    except Exception:
        return None
    try:
        pynvml.nvmlInit()
        device = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:
        return None

    def read():
        try:
            info = pynvml.nvmlDeviceGetMemoryInfo(device)
        except Exception:
            return None
        return info.used / (1024.0 * 1024.0)

    return read


def gpu_memory_reader():
    """Return a callable that reads current GPU memory in MiB, or ``None``."""
    if shutil.which("nvidia-smi"):
        return _nvidia_smi_mib
    return _pynvml_reader()


class PeakVramSampler(object):
    """Poll GPU memory in a background thread and keep the peak reading."""

    def __init__(self, reader, interval=0.1):
        self.reader = reader
        self.interval = interval
        self.peak = None
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if self.reader is None:
            return self
        self._thread = threading.Thread(target=self._run, name="profile-vram", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _run(self):
        while not self._stop.is_set():
            value = self.reader()
            if value is not None and (self.peak is None or value > self.peak):
                self.peak = value
            self._stop.wait(self.interval)


# -- timed copilot ---------------------------------------------------------

class TimedCopilot(object):
    """Forward every harness call to the real copilot and time it."""

    def __init__(self, copilot):
        self.copilot = copilot
        self.records = []

    def _call(self, name, *args, **kwargs):
        began = time.monotonic()
        error = None
        try:
            return getattr(self.copilot, name)(*args, **kwargs)
        except BaseException as exc:
            error = "%s: %s" % (type(exc).__name__, exc)
            raise
        finally:
            self.records.append(
                {
                    "call": name,
                    "seconds": round(time.monotonic() - began, 6),
                    "peak_ram_mib": peak_rss_mib(),
                    "error": error,
                }
            )

    def start(self, **params):
        return self._call("start", **params)

    def suggest(self, **params):
        return self._call("suggest", **params)

    def asked(self, **params):
        return self._call("asked", **params)

    def record(self, **params):
        return self._call("record", **params)

    def notes(self, **params):
        return self._call("notes", **params)

    def report(self, **params):
        return self._call("report", **params)

    def rank(self, **params):
        return self._call("rank", **params)


def limit_for(call):
    if call == "start":
        return float(limits.START_LIMIT_SECONDS)
    if call == "rank":
        return float(limits.RANK_LIMIT_SECONDS)
    return float(limits.CALL_LIMIT_SECONDS)


# -- backend detection -----------------------------------------------------

def backend_state(copilot):
    """Describe the backend that the session actually ended up using."""
    from interviewer import config

    session = getattr(copilot, "_session", None)
    llm = getattr(session, "_llm", None)
    llm_backend = getattr(llm, "backend", None) if llm is not None else None
    cuda_offload = None
    try:
        import llama_cpp

        load_dynamic = getattr(llama_cpp, "llama_supports_gpu_offload", None)
        cuda_offload = bool(load_dynamic()) if load_dynamic else None
    except Exception:
        cuda_offload = None
    gpu_reader = gpu_memory_reader()
    return {
        "configured": config.backend(),
        "llm_backend": llm_backend,
        "llama_cpp_available": _module_available("llama_cpp"),
        "cuda_gpu_offload": cuda_offload,
        "gpu_memory_readable": gpu_reader is not None,
    }


def _module_available(name):
    try:
        __import__(name)
    except Exception:
        return False
    return True


def _measurement_used(states):
    """True only when a llama/CUDA model was actually loaded and used."""
    for state in states:
        if state and state.get("llm_backend") == "llama" and state.get("cuda_gpu_offload"):
            return True
    return False


def model_state():
    """Describe the primary model from ``models.lock`` and the local file."""
    from interviewer import config

    lock = {}
    try:
        with open(config.models_lock_path(), "r", encoding="utf-8") as handle:
            lock = json.load(handle)
    except (OSError, ValueError):
        lock = {}
    primary = lock.get("primary") or {}
    path = os.environ.get("INTERVIEWER_MODEL_PATH") or primary.get("path")
    present = bool(path and os.path.isfile(path))
    return {
        "repo": primary.get("repo"),
        "revision": primary.get("revision"),
        "file": primary.get("file"),
        "expected_size": primary.get("size"),
        "expected_sha256": primary.get("sha256"),
        "path": path,
        "present": present,
        "actual_size": os.path.getsize(path) if present else None,
    }


# -- smoke gate ------------------------------------------------------------

def run_smoke_gate(work_dir):
    json_path = os.path.join(work_dir, "t4_smoke_gate.json")
    command = [sys.executable, GATE, "--json", json_path]
    began = time.monotonic()
    try:
        done = subprocess.run(
            command,
            cwd=REPO,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=900,
        )
        exit_code = done.returncode
        stdout = done.stdout.decode("utf-8", "replace")
        stderr = done.stderr.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        exit_code = None
        stdout = ""
        stderr = "timed out after 900 s"
    seconds = round(time.monotonic() - began, 3)
    parsed = None
    try:
        with open(json_path, "r", encoding="utf-8") as handle:
            parsed = json.load(handle)
    except (OSError, ValueError):
        parsed = None
    return {
        "command": " ".join(["python3", "scripts/t4_smoke_gate.py", "--json", "<tmp>/t4_smoke_gate.json"]),
        "exit_code": exit_code,
        "seconds": seconds,
        "measurement": bool(parsed and parsed.get("measurement")),
        "not_run": (parsed or {}).get("not_run"),
        "values": (parsed or {}).get("values"),
        "gates": (parsed or {}).get("gates"),
        "passed": (parsed or {}).get("passed"),
        "stdout": stdout.strip(),
        "stderr": stderr.strip(),
    }


# -- interview and rank ----------------------------------------------------

def run_one_interview(candidate, script, job, work_dir, vram):
    from copilot import Copilot

    timed = TimedCopilot(Copilot())
    out_dir = tempfile.mkdtemp(prefix="profile-%s-" % os.path.basename(candidate), dir=work_dir)
    captured = io.StringIO()
    began = time.monotonic()
    with contextlib.redirect_stdout(captured):
        result = run_interview(
            lambda data_dir, run_dir: (ClassSystem(copilot=timed), data_dir),
            "class",
            candidate=candidate,
            script=script,
            out_dir=out_dir,
            job_description=job,
        )
    total = round(time.monotonic() - began, 6)
    state = backend_state(timed.copilot)
    for record in timed.records:
        record["peak_vram_mib"] = None if vram.peak is None else round(vram.peak, 1)
        record["limit_seconds"] = limit_for(record["call"])
        record["passed"] = (
            record["error"] is None and record["seconds"] <= record["limit_seconds"]
        )
    return {
        "candidate": os.path.basename(os.path.normpath(candidate)),
        "exit_code": result.exit_code,
        "valid": result.valid,
        "problems": len(result.problems),
        "warnings": len(result.warnings),
        "total_seconds": total,
        "calls": timed.records,
        "backend": state,
        "run_dir": out_dir,
        "output": captured.getvalue().strip(),
    }


def run_rank(run_dirs, work_dir, vram):
    from copilot import Copilot

    timed = TimedCopilot(Copilot())
    out_dir = tempfile.mkdtemp(prefix="profile-rank-", dir=work_dir)
    captured = io.StringIO()
    began = time.monotonic()
    with contextlib.redirect_stdout(captured):
        result = harness_rank(timed, list(run_dirs), out_dir=out_dir)
    total = round(time.monotonic() - began, 6)
    state = backend_state(timed.copilot)
    for record in timed.records:
        record["peak_vram_mib"] = None if vram.peak is None else round(vram.peak, 1)
        record["limit_seconds"] = limit_for(record["call"])
        record["passed"] = record["error"] is None and record["seconds"] <= record["limit_seconds"]
    return {
        "exit_code": result.exit_code,
        "valid": result.valid,
        "problems": len(result.problems),
        "total_seconds": total,
        "calls": timed.records,
        "backend": state,
        "output": captured.getvalue().strip(),
    }


# -- report rendering ------------------------------------------------------

def _fmt(value, suffix=""):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return ("%.3f" % value) + suffix
    return str(value) + suffix


def _host_block(state):
    lines = [
        ("host", platform.node() or "unknown"),
        ("platform", platform.platform()),
        ("python", sys.version.split()[0]),
        ("cpu count", str(os.cpu_count())),
        ("configured backend", _fmt(state.get("configured"))),
        ("effective LLM backend", _fmt(state.get("llm_backend"))),
        ("llama_cpp importable", "yes" if state.get("llama_cpp_available") else "no"),
        (
            "CUDA GPU offload",
            "n/a" if state.get("cuda_gpu_offload") is None
            else ("yes" if state.get("cuda_gpu_offload") else "no"),
        ),
        ("GPU memory readable", "yes" if state.get("gpu_memory_readable") else "no"),
    ]
    out = ["| Field | Value |", "| --- | --- |"]
    out.extend("| %s | %s |" % row for row in lines)
    return "\n".join(out)


def _model_block(model):
    rows = [
        ("repo", _fmt(model.get("repo"))),
        ("revision", _fmt(model.get("revision"))),
        ("file", _fmt(model.get("file"))),
        ("expected size", _fmt(model.get("expected_size"), " bytes")),
        ("expected sha256", _fmt(model.get("expected_sha256"))),
        ("local path", _fmt(model.get("path"))),
        ("file present", "yes" if model.get("present") else "no"),
        ("actual size", _fmt(model.get("actual_size"), " bytes")),
    ]
    out = ["| Field | Value |", "| --- | --- |"]
    out.extend("| %s | %s |" % row for row in rows)
    if not model.get("present"):
        out.append("")
        out.append(
            "No GGUF model file is present on this host, so no model load or "
            "model-backed latency was measured. Set `INTERVIEWER_MODEL_PATH` "
            "to a verified model file to measure it."
        )
    return "\n".join(out)


def _call_table(rows):
    lines = [
        "| Call | Wall-clock s | Limit s | Peak RAM MiB | Peak VRAM MiB | Pass/fail |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            "| %s | %s | %s | %s | %s | %s |"
            % (
                row["call"],
                _fmt(row["seconds"]),
                _fmt(row["limit_seconds"]),
                _fmt(row.get("peak_ram_mib")),
                _fmt(row.get("peak_vram_mib")),
                "pass" if row.get("passed") else "fail",
            )
        )
    return "\n".join(lines)


def _gate_table(gate):
    values = gate.get("values") or {}
    gates = gate.get("gates") or {}
    lines = [
        "| Gate | Target | Observed | Result |",
        "| --- | --- | --- | --- |",
    ]
    for name, limit in GATE_LIMITS.items():
        if name not in values:
            continue
        observed = values.get(name)
        shown = _fmt(observed, " GiB" if name == "peak_vram_gib" else "")
        result = "pass" if gates.get(name) else "fail"
        lines.append("| `%s` | %s | %s | %s |" % (name, limit, shown, result))
    if not values:
        reason = gate.get("not_run") or gate.get("stderr") or "no result"
        lines.append("| (gate not run) | - | %s | not run |" % reason.replace("|", "/"))
    return "\n".join(lines)


def _t4_table():
    lines = ["| Gate | Target | Observed | Result |", "| --- | --- | --- | --- |"]
    for name, observed, target, result in T4_USER_SUPPLIED:
        lines.append("| `%s` | %s | %s | %s |" % (name, target, observed, result))
    return "\n".join(lines)


def render_markdown(data):
    measurement = data["measurement"]
    backend = data["backend"]
    label = (
        "T4 GPU measurement"
        if measurement
        else "CPU/template-mode measurement - NOT a T4 measurement"
    )
    out = []
    out.append("# Latency and memory profile")
    out.append("")
    out.append("- **Measurement kind:** %s" % label)
    out.append(
        "- **Backend actually used:** %s (configured: `%s`)"
        % (_fmt(backend.get("llm_backend")), _fmt(backend.get("configured")))
    )
    model = data.get("model") or {}
    out.append(
        "- **Model:** %s (present on this host: %s)"
        % (_fmt(model.get("file")), "yes" if model.get("present") else "no")
    )
    out.append(
        "- **Not a T4 measurement:** %s"
        % ("no" if measurement else "yes - CPU/template backend, no GPU model")
    )
    out.append("- **Generated (UTC):** %s" % data["generated_utc"])
    out.append("- **Command:** `%s`" % data["command"])
    out.append("")
    if not measurement:
        out.append(
            "> No GPU/CUDA backend was used for this run. The wall-clock and RAM "
            "numbers below come from the deterministic `template` backend on a "
            "CPU-only host. They are real measurements of this host, but they are "
            "**not** a T4 or GGUF measurement. VRAM and GGUF throughput could not "
            "be measured here."
        )
        out.append("")
    out.append("## Host and backend")
    out.append("")
    out.append(_host_block(backend))
    out.append("")
    out.append("## Model")
    out.append("")
    out.append(_model_block(data.get("model") or {}))
    out.append("")
    out.append("## T4 smoke gate (`scripts/t4_smoke_gate.py`)")
    out.append("")
    out.append("Exit code: %s. Measurement: %s." % (_fmt(data["smoke_gate"]["exit_code"]),
                                                  "true" if data["smoke_gate"]["measurement"] else "false"))
    if data["smoke_gate"].get("not_run"):
        out.append("")
        out.append("Not run: %s" % data["smoke_gate"]["not_run"])
    out.append("")
    out.append(_gate_table(data["smoke_gate"]))
    out.append("")
    out.append("## Interview calls")
    out.append("")
    out.append(
        "The `Peak RAM MiB` and `Peak VRAM MiB` columns are process/host "
        "high-water marks observed by the end of each call, not per-call "
        "allocations. `Pass/fail` compares the call's wall-clock time with the "
        "harness limit."
    )
    out.append("")
    for interview in data["interviews"]:
        out.append(
            "### %s (exit code %s, %d problem(s), total %.3f s)"
            % (
                interview["candidate"],
                interview["exit_code"],
                interview["problems"],
                interview["total_seconds"],
            )
        )
        out.append("")
        out.append(_call_table(interview["calls"]))
        out.append("")
    out.append("## Ranking")
    out.append("")
    rank = data["rank"]
    out.append(
        "Rank over %d finished reports (exit code %s). Total time: %.3f s."
        % (data["rank_report_count"], rank["exit_code"], rank["total_seconds"])
    )
    out.append("")
    out.append(_call_table(rank["calls"]))
    out.append("")
    out.append("## Totals")
    out.append("")
    out.append("| Item | Value |")
    out.append("| --- | ---: |")
    out.append("| Interview 1 total | %.3f s |" % data["interviews"][0]["total_seconds"])
    if len(data["interviews"]) > 1:
        out.append("| Interview 2 total | %.3f s |" % data["interviews"][1]["total_seconds"])
    out.append("| Rank total | %.3f s |" % data["rank"]["total_seconds"])
    out.append("| Process peak RAM | %s MiB |" % _fmt(data["process_peak_ram_mib"]))
    out.append("| Peak VRAM observed | %s MiB |" % _fmt(data["process_peak_vram_mib"]))
    out.append("")
    out.append("## User-supplied T4 measurement (not measured by this profiler)")
    out.append("")
    out.append(
        "These values were recorded by the user on a Kaggle T4 host and are "
        "copied from `doc/DESIGN.md` section 8.3. They are shown for reference "
        "only. They are **not** output of this host or this script."
    )
    out.append("")
    out.append(_t4_table())
    out.append("")
    out.append("## What could not be measured here")
    out.append("")
    if measurement:
        out.append("- Nothing in this list: a GPU backend was used.")
    else:
        out.append("- GPU VRAM (`nvidia-smi`/`pynvml` unavailable or no GPU).")
        out.append("- GGUF load time, prefill/decode throughput and greedy determinism.")
        out.append("- `llama-cpp-python` CUDA offload behavior.")
        out.append(
            "- Model-dependent per-call latency: the template backend does the "
            "same deterministic work without a model."
        )
    out.append("")
    return "\n".join(out)


# -- entry point -----------------------------------------------------------

def build_command(args):
    parts = ["python3", "scripts/profile_latency.py"]
    if args.out_dir and os.path.abspath(args.out_dir) != REPO:
        parts.extend(["--out-dir", os.path.abspath(args.out_dir)])
    return " ".join(parts)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Profile interview latency and memory.")
    parser.add_argument("--out-dir", default=REPO, help="where the two report files are written")
    parser.add_argument("--script", default=DEFAULT_SCRIPT)
    parser.add_argument("--job-description", default=DEFAULT_JOB)
    parser.add_argument(
        "--candidate", action="append", dest="candidates",
        help="candidate folder; repeat for more. Defaults to candidate_01 and candidate_02.",
    )
    parser.add_argument("--keep-runs", action="store_true", help="keep temporary run folders")
    args = parser.parse_args(argv)

    candidates = args.candidates or list(DEFAULT_CANDIDATES)
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    work_dir = tempfile.mkdtemp(prefix="interviewer-profile-")
    vram = PeakVramSampler(gpu_memory_reader()).start()
    try:
        gate = run_smoke_gate(work_dir)
        interviews = [
            run_one_interview(candidate, args.script, args.job_description, work_dir, vram)
            for candidate in candidates
        ]
        rank = run_rank([interview["run_dir"] for interview in interviews], work_dir, vram)
        process_peak_ram = peak_rss_mib()
    finally:
        vram.stop()

    states = [interview["backend"] for interview in interviews] + [rank["backend"]]
    measurement = _measurement_used(states)
    backend = interviews[0]["backend"] if interviews else rank["backend"]

    data = {
        "generated_utc": started_utc,
        "command": build_command(args),
        "measurement": measurement,
        "label": (
            "T4 GPU measurement" if measurement
            else "CPU/template-mode measurement; not a T4 measurement"
        ),
        "backend": backend,
        "model": model_state(),
        "not_a_t4_measurement": not measurement,
        "host": {
            "node": platform.node() or "unknown",
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
        },
        "smoke_gate": gate,
        "interviews": interviews,
        "rank": rank,
        "rank_report_count": len(interviews),
        "process_peak_ram_mib": process_peak_ram,
        "process_peak_vram_mib": None if vram.peak is None else round(vram.peak, 1),
        "t4_user_supplied": {
            "source": "doc/DESIGN.md section 8.3",
            "measured_by_profiler": False,
            "gates": [
                {"gate": name, "observed": observed, "target": target, "result": result}
                for name, observed, target, result in T4_USER_SUPPLIED
            ],
        },
    }

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "latency_report.json")
    md_path = os.path.join(out_dir, "latency_report.md")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write(render_markdown(data))

    if args.keep_runs:
        print("run folders kept in: %s" % work_dir)
    else:
        shutil.rmtree(work_dir, ignore_errors=True)

    print(
        "measurement=%s backend=%s gate_exit=%s interviews=%s rank_exit=%s"
        % (
            "true" if measurement else "false",
            backend.get("llm_backend"),
            gate.get("exit_code"),
            [interview["exit_code"] for interview in interviews],
            rank.get("exit_code"),
        )
    )
    print("wrote: %s" % md_path)
    print("wrote: %s" % json_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
