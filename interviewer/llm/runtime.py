"""Local model runtime (DESIGN section 10).

The default backend is the real local GPU pipeline.  On a machine without
``llama_cpp`` or CUDA the first load logs one line to stderr and the process
continues in ``template`` mode.  Loading never raises.

The model is loaded in a background thread started during ``Session.start`` and
joined only before the first LLM call, so the deterministic pipeline never
waits for a GPU load (DESIGN section 4.1 phase 1).
"""

import copy
import hashlib
import json
import os
import threading

from .. import config
from . import prompts, schemas

_MOCK = {
    "claims": {
        "claims": [
            {
                "text": "The project has a repository on branch main.",
                "status": "unverifiable",
                "kind": "technology",
            }
        ]
    },
    "jd_requirements": {
        "requirements": [
            {"text": "Write maintainable code.", "priority": "must", "type": "programming"}
        ]
    },
    "brief_summary": {"summary": "Repository-backed summary built from deterministic facts."},
    "question_bank": {
        "questions": [
            {
                "question": "Which part of this project did you write yourself?",
                "target_project": "",
                "area": "ownership",
            }
        ]
    },
    "claim_check": {"checks": []},
}

_MAX_TOKENS = {
    "claims": 512,
    "jd_requirements": 384,
    "brief_summary": 192,
    "question_bank": 256,
    "grade": 320,
    "claim_check": 640,
}

_CHUNK = 1024 * 1024

# Greedy decoding is fixed for every call.  The values are deliberately not
# read from the lock: a non-greedy sampler would make two runs of the same
# script differ (DESIGN sections 5.3 and 9).
_GREEDY = {
    "temperature": 0.0,
    "top_k": 1,
    "top_p": 1.0,
    "repeat_penalty": 1.0,
    "seed": 0,
}

# Capacity of the in-process KV cache when llama-cpp-python exposes
# ``LlamaRAMCache``.  One interview prefix plus one call suffix fits easily.
_RAM_CACHE_BYTES = 256 * 1024 * 1024

# One runtime per process for a given model path and construction settings.
_MODEL_CACHE = {}
_MODEL_CACHE_LOCK = threading.Lock()


def load_dynamic_backends(llama_cpp):
    """Load CUDA/ggml backend libraries next to ``llama_cpp``, if supported.

    Newer ``llama-cpp-python`` wheels ship the CUDA backend as a separate
    shared library.  Without this call ``llama_supports_gpu_offload()`` can
    report False even on a machine with a working GPU.  The loader is optional
    and a failure is only logged.
    """
    loader = getattr(llama_cpp, "ggml_backend_load_all_from_path", None)
    if loader is None:
        return
    try:
        base = os.path.dirname(os.path.abspath(getattr(llama_cpp, "__file__", "") or ""))
        lib = os.path.join(base, "lib")
        loader(os.fsencode(lib if os.path.isdir(lib) else base))
    except Exception as exc:
        config.log("dynamic backend load failed (%s); continuing" % (exc,))


def flash_attn_setting(runtime):
    """Return the flash-attention flag: env override, lock value, then config.

    Turing ``sm_75`` cards and greedy decoding are the reference target, so
    flash attention defaults to off (DESIGN section 8.5).
    """
    override = os.environ.get("INTERVIEWER_FLASH_ATTN")
    if override is not None and override.strip() in ("0", "1"):
        return override.strip() == "1"
    if isinstance(runtime, dict) and "flash_attn" in runtime:
        return bool(runtime["flash_attn"])
    return bool(config.MODEL_RUNTIME.get("flash_attn", False))


def _set_seed(model):
    setter = getattr(model, "set_seed", None)
    if setter is None:
        return
    try:
        setter(_GREEDY["seed"])
    except Exception:
        pass


def reset_model_state(model, seed=None):
    """Clear KV state (and optionally reseed) so a call starts from scratch.

    ``llama-cpp-python`` keeps the previous call's KV state and a token-level
    RAM cache between calls.  On the T4 that leak let a second identical prompt
    continue from the first call's state, which is the cross-call divergence
    the smoke gate's ``identical_greedy`` check caught.  ``Llama.reset`` is the
    documented way to clear it; the ``kv_cache_clear`` fallback covers versions
    that only expose the context.  Returns True when a reset was applied.

    The 256 MiB ``LlamaRAMCache`` stays installed: an exact prompt match can
    still reload precomputed KV instead of re-prefilling.
    """
    if model is None:
        return False
    reset = False
    resetter = getattr(model, "reset", None)
    if resetter is not None:
        try:
            resetter()
            reset = True
        except Exception:
            reset = False
    if not reset:
        ctx = getattr(model, "_ctx", None)
        clearer = getattr(ctx, "kv_cache_clear", None)
        if clearer is not None:
            try:
                clearer()
                setattr(model, "n_tokens", 0)
                reset = True
            except Exception:
                reset = False
    if seed is not None:
        setter = getattr(model, "set_seed", None)
        if setter is not None:
            try:
                setter(seed)
            except Exception:
                pass
    return reset


def load_lock(path=None):
    path = path or config.models_lock_path()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def _head_tail_digest(path, chunk=_CHUNK):
    """SHA-256 of the first and last 1 MiB, used as a fast file fingerprint.

    The lock stores the same digest, computed from HTTP range requests, so a
    5 GB model is verified without reading the whole file.  The full SHA-256 is
    still checked when ``INTERVIEWER_VERIFY_MODEL_HASH=1``.
    """
    size = os.path.getsize(path)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        digest.update(handle.read(min(chunk, size)))
        if size > chunk:
            handle.seek(max(0, size - chunk))
            digest.update(handle.read(min(chunk, size)))
    return digest.hexdigest()


def _full_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_model(path, record, log):
    """Check size and fingerprint against the lock; ``False`` means fall back."""
    try:
        size = os.path.getsize(path)
    except OSError:
        log("model file not found at %s; using template" % path)
        return False
    expected_size = record.get("size")
    if expected_size is not None and size != expected_size:
        log("model size mismatch (%d != %d); using template" % (size, expected_size))
        return False
    expected_digest = record.get("head_tail_sha256")
    if expected_digest is not None:
        if _head_tail_digest(path) != expected_digest:
            log("model head/tail sha256 mismatch; using template")
            return False
    elif os.environ.get("INTERVIEWER_VERIFY_MODEL_HASH") == "1" and record.get("sha256"):
        if _full_digest(path) != record.get("sha256"):
            log("model sha256 mismatch; using template")
            return False
    return True


def _fallback_record(fallback):
    files = fallback.get("files") or []
    if not files:
        return dict(fallback)
    first = files[0]
    record = {"size": first.get("size")}
    if first.get("head_tail_sha256") is not None:
        record["head_tail_sha256"] = first["head_tail_sha256"]
    return record


def _fallback_path(primary_path, fallback):
    override = os.environ.get("INTERVIEWER_MODEL_FALLBACK_PATH")
    if override:
        return override
    files = fallback.get("files") or []
    if not files:
        return None
    base = os.path.dirname(primary_path) if primary_path else os.curdir
    return os.path.join(base, files[0].get("name", ""))


class LLM(object):
    def __init__(self, backend, model=None, lock=None):
        self.backend = backend
        self._model = model
        self._lock = lock or {}
        self._uses = 0
        self._loader = None
        self._memo = {}
        self._pending_reset = False

    @classmethod
    def load(cls, lock=None):
        data = lock if isinstance(lock, dict) else load_lock(lock)
        backend = config.backend()
        key = _instance_key(backend, data)
        with _MODEL_CACHE_LOCK:
            existing = _MODEL_CACHE.get(key)
        if existing is not None:
            return existing
        instance = cls(backend, None, data)
        if backend == "llama":
            # Start the load now; it is joined by the first LLM call, not by
            # the deterministic pipeline (DESIGN section 4.1 phase 1).
            instance._loader = threading.Thread(
                target=instance._load_backend,
                name="interviewer-llm-load",
                daemon=True,
            )
        with _MODEL_CACHE_LOCK:
            existing = _MODEL_CACHE.get(key)
            if existing is not None:
                return existing
            _MODEL_CACHE[key] = instance
        if instance._loader is not None:
            instance._loader.start()
        return instance

    def runtime_settings(self):
        """The runtime block from ``models.lock`` (DESIGN section 10)."""
        runtime = self._lock.get("runtime")
        if isinstance(runtime, dict):
            return runtime
        # Only a caller that supplied no lock at all (for example the unit
        # suite) reaches this fallback.
        return dict(config.MODEL_RUNTIME)

    def _load_backend(self):
        try:
            import llama_cpp
        except Exception as exc:  # ImportError, OSError from a broken wheel
            config.log("llama backend unavailable (%s); using template" % (exc,))
            self.backend = "template"
            return
        # CUDA is a separately loaded ggml backend in recent wheels.  Load it
        # before any GPU-offload query or model construction.
        load_dynamic_backends(llama_cpp)
        runtime = self.runtime_settings()
        primary = self._lock.get("primary") or {}
        path = os.environ.get("INTERVIEWER_MODEL_PATH") or primary.get("path")
        model = None
        if path and _check_model(path, primary, config.log):
            model = self._create(llama_cpp, path, runtime)
        if model is None:
            fallback = self._lock.get("fallback") or {}
            fallback_path = _fallback_path(path, fallback)
            if fallback_path and _check_model(
                fallback_path, _fallback_record(fallback), config.log
            ):
                model = self._create(llama_cpp, fallback_path, runtime)
        if model is None:
            self.backend = "template"
            return
        self._model = model
        self.backend = "llama"

    def _create(self, llama_cpp, path, runtime):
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
            config.log("llama load failed (%s); using template" % (exc,))
            return None
        # One model instance per process.  Reuse the KV prefix across calls so
        # a second identical prompt only pays for the new suffix (DESIGN 8.5).
        cache_class = getattr(llama_cpp, "LlamaRAMCache", None)
        if cache_class is not None:
            try:
                model.set_cache(cache_class(capacity_bytes=_RAM_CACHE_BYTES))
            except Exception as exc:
                config.log("prefix cache unavailable (%s); continuing" % (exc,))
        _set_seed(model)
        return model

    def _ensure_loaded(self):
        loader = self._loader
        if loader is not None:
            loader.join()
            self._loader = None
            if self._pending_reset:
                self._pending_reset = False
                self._reset_model()
        return self.backend == "llama" and self._model is not None

    def reset(self):
        """Clear the prompt memo and the model KV state; never recreate it."""
        self._uses = 0
        self._memo = {}
        loader = self._loader
        if loader is not None and getattr(loader, "is_alive", lambda: False)():
            # The background loader may be halfway through constructing the
            # model.  Apply the reset as soon as it is joined.
            self._pending_reset = True
            return
        self._reset_model()

    def _reset_model(self):
        reset_model_state(self._model)

    def generate(self, kind, payload, deadline=None):
        """Return one dict or ``None`` when the caller must use a template."""
        if deadline is not None and deadline.expired():
            return None
        self._ensure_loaded()
        if self.backend == "template":
            return None
        if self.backend == "mock":
            return copy.deepcopy(_MOCK.get(kind, {}))
        if self._model is None:
            return None
        text_payload = _as_text(payload)
        schema = schemas.CALL_SCHEMAS.get(kind)
        memo_key = _memo_key(kind, text_payload, schema, _MAX_TOKENS.get(kind, 384))
        if memo_key in self._memo:
            return copy.deepcopy(self._memo[memo_key])
        system, user = prompts.envelope(kind, text_payload)
        options = dict(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=_GREEDY["temperature"],
            top_k=_GREEDY["top_k"],
            top_p=_GREEDY["top_p"],
            repeat_penalty=_GREEDY["repeat_penalty"],
            seed=_GREEDY["seed"],
            max_tokens=_MAX_TOKENS.get(kind, 384),
        )
        if schema is not None:
            options["response_format"] = {"type": "json_object", "schema": schema}
        # Clear KV state and reseed before every generation.  A previous call
        # leaves its KV and a token-level cache entry behind; on the T4 that
        # leak let a second identical prompt continue from the first call's
        # state (the smoke gate's identical_greedy failure).  The 256 MiB
        # LlamaRAMCache remains installed, so an exact prompt match can still
        # reload precomputed KV instead of re-prefilling.
        reset_model_state(self._model, seed=_GREEDY["seed"])
        try:
            response = self._model.create_chat_completion(**options)
            content = response["choices"][0]["message"]["content"]
            data = json.loads(content)
        except Exception as exc:
            config.log("generation failed (%s); using template" % (exc,))
            return None
        self._uses += 1
        if not isinstance(data, dict):
            return None
        self._memo[memo_key] = data
        return copy.deepcopy(data)


def _instance_key(backend, data):
    """Identity of one process-wide model instance (path plus settings)."""
    runtime = data.get("runtime") if isinstance(data, dict) else None
    if not isinstance(runtime, dict):
        runtime = config.MODEL_RUNTIME
    primary = data.get("primary") or {} if isinstance(data, dict) else {}
    path = os.environ.get("INTERVIEWER_MODEL_PATH") or primary.get("path")
    if not path and isinstance(data, dict):
        path = _fallback_path(path, data.get("fallback") or {})
    return (
        backend,
        path,
        runtime.get("n_ctx", 16384),
        runtime.get("n_batch", 512),
        runtime.get("n_ubatch", 512),
        runtime.get("n_gpu_layers", -1),
        bool(flash_attn_setting(runtime)),
    )


def _memo_key(kind, payload_text, schema, max_tokens):
    digest = hashlib.sha256()
    digest.update(kind.encode("utf-8", "replace"))
    digest.update(b"\x00")
    digest.update(payload_text.encode("utf-8", "replace"))
    digest.update(b"\x00")
    digest.update(json.dumps(schema, sort_keys=True).encode("utf-8", "replace"))
    digest.update(b"\x00")
    digest.update(str(max_tokens).encode("ascii"))
    return digest.hexdigest()


def _as_text(payload):
    try:
        return json.dumps(payload, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(payload)
