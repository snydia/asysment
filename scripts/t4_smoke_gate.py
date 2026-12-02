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
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from interviewer import config  # noqa: E402
from interviewer.llm.runtime import load_dynamic_backends  # noqa: E402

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


class _VramSampler(object):
    """Poll ``nvidia-smi`` in a background thread and keep the peak reading."""

    def __init__(self, interval=0.05):
        self.interval = interval
        self.peak = None
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, name="t4-vram", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        return False

    def _run(self):
        while not self._stop.is_set():
            value = _nvidia_used_gib()
            if value is not None and (self.peak is None or value > self.peak):
                self.peak = value
            self._stop.wait(self.interval)


def _static_prefix():
    """A deterministic static prefix of roughly 4,096 tokens.

    A tiny six-token prompt cannot measure prefill throughput or prefix reuse;
    this prefix is long enough that the measurement is meaningful.
    """
    sentence = "the quick brown fox jumps over the lazy dog"
    return " ".join([sentence] * 456) + " "


def _timings_from_response(response):
    timings = response.get("timings") or {}
    return (
        timings.get("prompt_per_second"),
        timings.get("predicted_per_second"),
        timings.get("prompt_ms"),
    )


def _timings_from_eval(model, prefix, decode_tokens=8):
    """Explicit timings from ``Llama.eval`` and token counters.

    Used only when the response carries no ``timings`` dict.  Returns
    ``(prefill_per_second, decode_per_second, prefill_ms)`` or ``None`` when
    even the explicit path is unavailable.
    """
    try:
        tokens = model.tokenize(prefix.encode("utf-8"))
        if not tokens:
            return None
        began = time.monotonic()
        model.eval(tokens)
        prefill_seconds = time.monotonic() - began
        if prefill_seconds <= 0:
            return None
        prefill = len(tokens) / prefill_seconds
        single = tokens[-1:]
        began = time.monotonic()
        for _ in range(decode_tokens):
            model.eval(single)
        decode_seconds = time.monotonic() - began
        decode = (decode_tokens / decode_seconds) if decode_seconds > 0 else None
        return prefill, decode, prefill_seconds * 1000.0
    except Exception:
        return None


def _one_call(model, prefix):
    setter = getattr(model, "set_seed", None)
    if setter is not None:
        try:
            setter(0)
        except Exception:
            pass
    response = model.create_completion(
        prefix + "Return the single word ready.",
        max_tokens=16,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        repeat_penalty=1.0,
        seed=0,
    )
    text = response["choices"][0]["text"]
    prefill, decode, prompt_ms = _timings_from_response(response)
    if prefill is None or decode is None:
        explicit = _timings_from_eval(model, prefix)
        if explicit is not None:
            prefill = prefill if prefill is not None else explicit[0]
            decode = decode if decode is not None else explicit[1]
            prompt_ms = prompt_ms if prompt_ms is not None else explicit[2]
    return text, prefill, decode, prompt_ms


def _run_mock():
    values = dict(MOCK)
    ok = all(_passes(name, values[name]) for name, _label, _limit in GATES)
    return values, ok, "mock"


def _token_ids(model, text):
    tokenize = getattr(model, "tokenize", None)
    if tokenize is None:
        return None
    try:
        return list(tokenize(text.encode("utf-8")))
    except Exception:
        return None


def _report_token_difference(model, first_text, second_text):
    """Explain a greedy mismatch on stderr (DESIGN section 8.5 determinism)."""
    first_ids = _token_ids(model, first_text)
    second_ids = _token_ids(model, second_text)
    index = 0
    first_id = second_id = None
    if first_ids is not None and second_ids is not None:
        for index in range(min(len(first_ids), len(second_ids))):
            if first_ids[index] != second_ids[index]:
                break
        else:
            index = min(len(first_ids), len(second_ids))
        first_id = first_ids[index] if index < len(first_ids) else None
        second_id = second_ids[index] if index < len(second_ids) else None
    # The token index is not a character offset: compute the fragment offset
    # from the two texts themselves.
    char_index = 0
    for char_index in range(min(len(first_text), len(second_text))):
        if first_text[char_index] != second_text[char_index]:
            break
    else:
        char_index = min(len(first_text), len(second_text))
    window = 60
    first_fragment = first_text[max(0, char_index - window):char_index + window]
    second_fragment = second_text[max(0, char_index - window):char_index + window]
    sys.stderr.write(
        "t4_smoke_gate: greedy output differs at token %d: first=%r second=%r "
        "first_fragment=%r second_fragment=%r\n"
        % (index, first_id, second_id, first_fragment, second_fragment)
    )
    sys.stderr.flush()


def _run_llama(lock_path, model_path):
    try:
        import llama_cpp
    except Exception as exc:
        return None, False, "llama backend unavailable: %s" % (exc,)
    # Load the CUDA/ggml backend before asking whether GPU offload is possible.
    load_dynamic_backends(llama_cpp)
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
    runtime = (lock.get("runtime") or {}) or dict(config.MODEL_RUNTIME)
    began = time.monotonic()
    try:
        model = llama_cpp.Llama(
            model_path=path,
            n_ctx=runtime.get("n_ctx", 16384),
            n_batch=runtime.get("n_batch", 512),
            n_ubatch=runtime.get("n_ubatch", 512),
            n_gpu_layers=runtime.get("n_gpu_layers", -1),
            flash_attn=runtime.get("flash_attn", False),
            verbose=False,
        )
    except Exception as exc:
        return None, False, "model load failed: %s" % (exc,)
    load_seconds = time.monotonic() - began
    cache_class = getattr(llama_cpp, "LlamaRAMCache", None)
    if cache_class is not None:
        try:
            model.set_cache(cache_class(capacity_bytes=256 * 1024 * 1024))
        except Exception:
            pass
    # Both calls share one cache/reset discipline: clear state once before the
    # pair, then issue the same request twice so the second one reuses the
    # longest common prefix.
    resetter = getattr(model, "reset", None)
    if resetter is not None:
        try:
            resetter()
        except Exception:
            pass
    prefix = _static_prefix()
    try:
        first_text, first_prefill, first_decode, first_ms = _one_call(model, prefix)
        # Peak VRAM is measured during the second identical call only.
        with _VramSampler() as sampler:
            second_text, second_prefill, second_decode, second_ms = _one_call(model, prefix)
        vram = sampler.peak
    except Exception as exc:
        return None, False, "generation failed: %s" % (exc,)
    prefill = second_prefill
    decode = second_decode
    ratio = None
    if first_ms and second_ms is not None:
        ratio = second_ms / first_ms
    identical = first_text == second_text
    if not identical:
        _report_token_difference(model, first_text, second_text)
    values = {
        "cuda_visible": 1,
        "load_seconds": load_seconds,
        "prefill_tokens_per_second": prefill,
        "decode_tokens_per_second": decode,
        "peak_vram_gib": vram,
        "identical_greedy": 1 if identical else 0,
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
