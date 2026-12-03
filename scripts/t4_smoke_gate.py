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
from interviewer.llm.runtime import (  # noqa: E402
    flash_attn_setting,
    load_dynamic_backends,
    reset_model_state,
)

# Qwen3's soft switch for disabling the reasoning trace.  It is part of the
# prompt text so both greedy calls take the same (non-thinking) branch.
_NO_THINK = " /no_think"
_PROMPT_SUFFIX = "Return the single word ready." + _NO_THINK
_GENERATE_MAX_TOKENS = 16
_DECODE_TOKENS = 8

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


def _gate_ok(values, reuse_verified=True):
    """Every gate present and passing, and the reuse ratio independently proven."""
    return all(
        values.get(name) is not None and _passes(name, values[name])
        for name, _label, _limit in GATES
    ) and bool(reuse_verified)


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


def _reset_state(model):
    """Put the model into a clean state: KV reset and greedy RNG reseeded.

    Every measurement below starts here.  ``LlamaRAMCache`` can restore a
    saved state that includes tokens a previous call generated; that is the
    cross-call leak which made the first T4 greedy call continue raw text while
    the second one emitted a thinking block.  The runtime keeps its cache; the
    gate resets explicitly and detaches the cache so both calls start equal.
    """
    return reset_model_state(model, seed=0)


def _disable_cache(model):
    """Detach the token-level KV cache for the gate's explicit measurements.

    A cache restore of the whole prompt would turn the "incremental" timing
    into a state load and fake a small prefix-reuse ratio.  The gate measures
    KV reuse directly through ``eval`` instead, so it runs without the cache.
    """
    setter = getattr(model, "set_cache", None)
    if setter is None:
        return False
    try:
        setter(None)
        return True
    except Exception:
        return False


def _greedy_text(model, prompt):
    response = model.create_completion(
        prompt,
        max_tokens=_GENERATE_MAX_TOKENS,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        repeat_penalty=1.0,
        seed=0,
    )
    return response["choices"][0]["text"]


def _greedy_gate(model, prompt):
    """Run one greedy prompt twice, each from an identical clean KV state.

    Returns ``(identical, first_text, second_text)``.  Both generated text and
    token IDs are compared; a mismatch is explained on stderr with the first
    differing token and the surrounding fragments.
    """
    _reset_state(model)
    first = _greedy_text(model, prompt)
    _reset_state(model)
    second = _greedy_text(model, prompt)
    first_ids = _token_ids(model, first)
    second_ids = _token_ids(model, second)
    identical = first == second and (
        first_ids is None or second_ids is None or first_ids == second_ids
    )
    if not identical:
        _report_token_difference(model, first, second)
    return identical, first, second


def _as_floats(values):
    try:
        items = list(values)
    except TypeError:
        return None
    result = []
    for value in items:
        try:
            result.append(float(value))
        except (TypeError, ValueError):
            return None
    return result or None


def _final_row(scores):
    """Last logits row from a 2-D ``(n_tokens, vocab)`` or 1-D array."""
    try:
        row = scores[-1]
    except (TypeError, IndexError, KeyError):
        return None
    values = _as_floats(row)
    if values is not None:
        return values
    # A one-dimensional array is already the logits of a single token.
    return _as_floats(scores)


def _all_zero(values):
    """True for a logits row that carries no distribution (an unfilled row).

    Some llama.cpp builds only populate row 0 of the fixed score matrix, so
    reading a later row yields zeros.  Zeros are not a distribution: treating
    them as logits would let two unrelated zero rows "verify" prefix reuse.
    """
    return bool(values) and all(value == 0.0 for value in values)


def _last_logits(model):
    """Next-token logits after the last ``eval``, from whichever API exists.

    ``llama-cpp-python`` exposes them as ``scores``/``_scores`` (two- or
    one-dimensional, and possibly a fixed ``n_ctx`` matrix indexed by
    ``n_tokens``) or through ``_ctx.get_logits()``.  An all-zero row is
    rejected: it means that row was never filled, not that the model is sure.
    """
    for attribute in ("scores", "_scores"):
        try:
            scores = getattr(model, attribute, None)
        except Exception:
            scores = None
        if scores is None:
            continue
        n_tokens = getattr(model, "n_tokens", None)
        if isinstance(n_tokens, int) and 0 < n_tokens:
            try:
                row = _as_floats(scores[n_tokens - 1])
            except (TypeError, IndexError, KeyError):
                row = None
            if row is not None and not _all_zero(row):
                return row
        row = _final_row(scores)
        if row is not None and not _all_zero(row):
            return row
    try:
        ctx = getattr(model, "_ctx", None)
    except Exception:
        ctx = None
    getter = getattr(ctx, "get_logits", None)
    if getter is not None:
        try:
            row = _final_row(getter())
        except Exception:
            return None
        if row is not None and not _all_zero(row):
            return row
    return None


def _argmax(values):
    best_index = 0
    best_value = values[0]
    for index in range(1, len(values)):
        if values[index] > best_value:
            best_index = index
            best_value = values[index]
    return best_index


def _verify_next_token(full_logits, incremental_logits):
    """True/False/None: did the incremental path reproduce the full eval?

    Equivalence is behavioural: the greedy argmax (the next token the model
    would emit) must be identical.  Full-sequence and incremental eval batch
    matmuls differently, so fp16 logits can drift past any fixed tolerance even
    when the cache reused the prefix correctly; comparing the argmax proves the
    reuse without rejecting genuine GPU runs.  ``None`` means the model exposed
    no logits (or only unfilled all-zero rows), so the ratio cannot be proven
    and must not be reported.
    """
    if not full_logits or not incremental_logits:
        return None
    if _all_zero(full_logits) or _all_zero(incremental_logits):
        # A zero row is an unfilled score buffer, not evidence of equivalence.
        return None
    if len(full_logits) != len(incremental_logits):
        return False
    return _argmax(full_logits) == _argmax(incremental_logits)


def _measure_kv_reuse(model, prefix, suffix, decode_tokens=_DECODE_TOKENS):
    """Time a real incremental prefill and prove that it reused the prefix KV.

    ``full_ms`` is a reset plus one ``eval(prefix_tokens + suffix_tokens)``.
    ``incremental_ms`` is a reset, an untimed ``eval(prefix_tokens)``, then a
    timed ``eval(suffix_tokens)`` -- the cost a cached continuation actually
    pays.  ``ratio = incremental_ms / full_ms`` is reported only when the
    incremental path produces the same greedy next token as the full eval, so
    an empty or stale cache cannot fake a small ratio.
    """
    prefix_tokens = _token_ids(model, prefix)
    suffix_tokens = _token_ids(model, suffix)
    if not prefix_tokens or not suffix_tokens:
        sys.stderr.write("t4_smoke_gate: prefix reuse not measured: no tokenizer\n")
        return None
    _reset_state(model)
    began = time.monotonic()
    model.eval(prefix_tokens + suffix_tokens)
    full_ms = (time.monotonic() - began) * 1000.0
    full_logits = _last_logits(model)
    prefill = None
    if full_ms > 0:
        prefill = (len(prefix_tokens) + len(suffix_tokens)) / (full_ms / 1000.0)
    # Decode throughput: one token at a time on top of the full prompt state.
    began = time.monotonic()
    single = suffix_tokens[-1:]
    for _ in range(decode_tokens):
        model.eval(single)
    decode_ms = (time.monotonic() - began) * 1000.0
    decode = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 else None
    _reset_state(model)
    model.eval(prefix_tokens)
    began = time.monotonic()
    model.eval(suffix_tokens)
    incremental_ms = (time.monotonic() - began) * 1000.0
    incremental_logits = _last_logits(model)
    verified = _verify_next_token(full_logits, incremental_logits)
    full_token = _argmax(full_logits) if full_logits else None
    incremental_token = _argmax(incremental_logits) if incremental_logits else None
    ratio = None
    if verified is None:
        sys.stderr.write(
            "t4_smoke_gate: prefix reuse cannot be verified: "
            "the model exposes no next-token logits\n"
        )
    elif not verified:
        sys.stderr.write(
            "t4_smoke_gate: prefix reuse verification failed: "
            "full next token %r, incremental next token %r; ratio withheld\n"
            % (full_token, incremental_token)
        )
    elif full_ms > 0 and incremental_ms > 0:
        ratio = incremental_ms / full_ms
    return {
        "ratio": ratio,
        "full_ms": full_ms,
        "incremental_ms": incremental_ms,
        "prefill_tokens_per_second": prefill,
        "decode_tokens_per_second": decode,
        "verified": bool(verified),
        "full_token": full_token,
        "incremental_token": incremental_token,
    }


def _measure_model(model, prefix, suffix):
    """All live-model gates: greedy identity plus explicit KV-reuse timing."""
    identical, _first, _second = _greedy_gate(model, prefix + suffix)
    reuse = _measure_kv_reuse(model, prefix, suffix)
    if reuse is None:
        reuse = {
            "ratio": None,
            "prefill_tokens_per_second": None,
            "decode_tokens_per_second": None,
            "verified": False,
        }
    return {
        "identical_greedy": 1 if identical else 0,
        "prefix_reuse_ratio": reuse["ratio"],
        "reuse_verified": reuse["verified"],
        "prefill_tokens_per_second": reuse["prefill_tokens_per_second"],
        "decode_tokens_per_second": reuse["decode_tokens_per_second"],
    }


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
            flash_attn=flash_attn_setting(runtime),
            verbose=False,
        )
    except Exception as exc:
        return None, False, "model load failed: %s" % (exc,)
    load_seconds = time.monotonic() - began
    # The gate times KV reuse explicitly, so detach the token-level RAM cache;
    # a whole-prompt cache restore would otherwise fake the incremental timing.
    _disable_cache(model)
    prefix = _static_prefix()
    suffix = _PROMPT_SUFFIX
    try:
        # Peak VRAM is sampled while the measured calls run.
        with _VramSampler() as sampler:
            measured = _measure_model(model, prefix, suffix)
        vram = sampler.peak
    except Exception as exc:
        return None, False, "generation failed: %s" % (exc,)
    if measured["prefix_reuse_ratio"] is None:
        sys.stderr.write(
            "t4_smoke_gate: prefix reuse ratio withheld; "
            "the incremental prefill was not proven equivalent to the full eval\n"
        )
    values = {
        "cuda_visible": 1,
        "load_seconds": load_seconds,
        "prefill_tokens_per_second": measured["prefill_tokens_per_second"],
        "decode_tokens_per_second": measured["decode_tokens_per_second"],
        "peak_vram_gib": vram,
        "identical_greedy": measured["identical_greedy"],
        "prefix_reuse_ratio": measured["prefix_reuse_ratio"],
    }
    ok = _gate_ok(values, measured["reuse_verified"])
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
