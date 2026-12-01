#!/usr/bin/env python3
"""T4 smoke gate (DESIGN section 10).

Exit 0 only when every gate passes, 1 when a gate fails, and 3 when the tool
cannot run and must not claim a measurement.  ``--backend mock`` exercises the
gate logic with a deterministic fake runtime; those numbers are labelled mock.
"""

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from interviewer import config  # noqa: E402

GATES = (
    ("cuda_visible", "CUDA visible with n_gpu_layers=-1", 1),
    ("load_seconds", "Load time at most 35 s", 35.0),
    ("prefill_tokens_per_second", "Prefill at least 800 tok/s", 800.0),
    ("decode_tokens_per_second", "Decode at least 25 tok/s", 25.0),
    ("peak_vram_gib", "Peak VRAM on the second call at most 9.5 GiB", 9.5),
    ("identical_greedy", "Two greedy runs produce identical tokens", 1),
    ("prefix_reuse_ratio", "Second prefill below 0.5 of the first", 0.5),
)

MOCK = {
    "cuda_visible": 1,
    "load_seconds": 6.0,
    "prefill_tokens_per_second": 1200.0,
    "decode_tokens_per_second": 40.0,
    "peak_vram_gib": 7.5,
    "identical_greedy": 1,
    "prefix_reuse_ratio": 0.3,
}


def _passes(name, value):
    if name in ("cuda_visible", "identical_greedy"):
        return bool(value)
    if name == "prefix_reuse_ratio":
        return float(value) < 0.5
    limit = dict((key, limit) for key, _label, limit in GATES)[name]
    if name in ("load_seconds", "peak_vram_gib"):
        return float(value) <= limit
    return float(value) >= limit


def _table(label, values):
    lines = ["%-32s %-12s %-10s %s" % ("gate", "value", "limit", "result")]
    for name, description, limit in GATES:
        value = values.get(name)
        shown = "n/a" if value is None else (("%.3f" % value) if isinstance(value, float) else str(value))
        result = "pass" if value is not None and _passes(name, value) else "fail"
        lines.append("%-32s %-12s %-10s %s" % (name, shown, limit, result))
    return "%s backend\n%s" % (label, "\n".join(lines))


def _not_run(reason):
    print("not run: %s" % reason)
    return 3


def _nvidia_used_gib():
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
            values.append(float(line.strip()) / 1024.0)
        except ValueError:
            continue
    return max(values) if values else None


def _run_mock():
    values = dict(MOCK)
    ok = all(_passes(name, values[name]) for name, _label, _limit in GATES)
    return values, ok, "mock"


def _run_llama(lock_path, model_path):
    try:
        import llama_cpp
    except Exception as exc:
        return None, False, "llama backend unavailable: %s" % (exc,)
    try:
        with open(lock_path, "r", encoding="utf-8") as handle:
            lock = json.load(handle)
    except (OSError, ValueError) as exc:
        return None, False, "model lock cannot be read: %s" % (exc,)
    path = model_path or os.environ.get("INTERVIEWER_MODEL_PATH") or (
        lock.get("primary") or {}
    ).get("path")
    if not path or not os.path.isfile(path):
        return None, False, "no GGUF model file is available"
    if not llama_cpp.llama_supports_gpu_offload():
        return None, False, "CUDA is not visible to llama-cpp-python"
    runtime = dict(config.MODEL_RUNTIME)
    began = time.monotonic()
    try:
        model = llama_cpp.Llama(
            model_path=path,
            n_ctx=runtime["n_ctx"],
            n_batch=runtime["n_batch"],
            n_ubatch=runtime["n_ubatch"],
            n_gpu_layers=runtime["n_gpu_layers"],
            flash_attn=runtime["flash_attn"],
            verbose=False,
        )
    except Exception as exc:
        return None, False, "model load failed: %s" % (exc,)
    load_seconds = time.monotonic() - began
    prompt = "Return the single word ready."
    texts = []
    timings = []
    try:
        for _ in range(2):
            response = model.create_completion(
                prompt,
                max_tokens=16,
                temperature=0.0,
                top_k=1,
                seed=0,
            )
            texts.append(response["choices"][0]["text"])
            timings.append(response.get("timings") or {})
    except Exception as exc:
        return None, False, "generation failed: %s" % (exc,)
    vram = _nvidia_used_gib()
    first = timings[0]
    second = timings[1]
    prefill = second.get("prompt_per_second") or first.get("prompt_per_second")
    decode = second.get("predicted_per_second") or first.get("predicted_per_second")
    first_ms = first.get("prompt_ms") or 0.0
    second_ms = second.get("prompt_ms")
    ratio = (second_ms / first_ms) if first_ms and second_ms is not None else None
    values = {
        "cuda_visible": 1,
        "load_seconds": load_seconds,
        "prefill_tokens_per_second": prefill,
        "decode_tokens_per_second": decode,
        "peak_vram_gib": vram,
        "identical_greedy": 1 if texts[0] == texts[1] else 0,
        "prefix_reuse_ratio": ratio,
    }
    ok = all(
        values[name] is not None and _passes(name, values[name])
        for name, _label, _limit in GATES
    )
    return values, ok, "llama"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the T4 GPU smoke gate.")
    parser.add_argument("--lock", default="models.lock")
    parser.add_argument("--backend", choices=("llama", "mock"), default="llama")
    parser.add_argument("--json", help="write the machine-readable result here")
    parser.add_argument("--model", help="override the GGUF path")
    args = parser.parse_args(argv)
    if args.backend == "mock":
        values, ok, label = _run_mock()
        measurement = False
    else:
        values, ok, label = _run_llama(args.lock, args.model)
        measurement = True
    if values is None:
        if args.json:
            with open(args.json, "w", encoding="utf-8") as handle:
                json.dump({"backend": args.backend, "measurement": False, "not_run": label}, handle, indent=1)
        return _not_run(label)
    print(_table(label, values))
    result = {
        "backend": args.backend,
        "label": label,
        "measurement": bool(measurement and label == "llama"),
        "values": values,
        "gates": dict(
            (name, bool(values.get(name) is not None and _passes(name, values[name])))
            for name, _label, _limit in GATES
        ),
        "passed": ok,
    }
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=1, sort_keys=True)
            handle.write("\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
