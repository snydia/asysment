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
}

_MAX_TOKENS = {
    "claims": 512,
    "jd_requirements": 384,
    "brief_summary": 192,
    "question_bank": 256,
}

_CHUNK = 1024 * 1024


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

    @classmethod
    def load(cls, lock=None):
        data = lock if isinstance(lock, dict) else load_lock(lock)
        backend = config.backend()
        if backend == "mock":
            return cls("mock", None, data)
        if backend != "llama":
            return cls("template", None, data)
        instance = cls("llama", None, data)
        # Start the load now; it is joined by the first LLM call, not by the
        # deterministic pipeline (DESIGN section 4.1 phase 1).
        instance._loader = threading.Thread(
            target=instance._load_backend,
            name="interviewer-llm-load",
            daemon=True,
        )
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
            return llama_cpp.Llama(
                model_path=path,
                n_ctx=runtime.get("n_ctx", 16384),
                n_batch=runtime.get("n_batch", 512),
                n_ubatch=runtime.get("n_ubatch", 512),
                n_gpu_layers=runtime.get("n_gpu_layers", -1),
                flash_attn=runtime.get("flash_attn", True),
                verbose=False,
            )
        except Exception as exc:
            config.log("llama load failed (%s); using template" % (exc,))
            return None

    def _ensure_loaded(self):
        loader = self._loader
        if loader is not None:
            loader.join()
            self._loader = None
        return self.backend == "llama" and self._model is not None

    def reset(self):
        self._uses = 0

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
        system, user = prompts.envelope(kind, _as_text(payload))
        runtime = self.runtime_settings()
        options = dict(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=runtime.get("temperature", 0.0),
            top_k=runtime.get("top_k", 1),
            top_p=runtime.get("top_p", 1.0),
            repeat_penalty=runtime.get("repeat_penalty", 1.0),
            seed=runtime.get("seed", 0),
            max_tokens=_MAX_TOKENS.get(kind, 384),
        )
        schema = schemas.CALL_SCHEMAS.get(kind)
        if schema is not None:
            options["response_format"] = {"type": "json_object", "schema": schema}
        try:
            response = self._model.create_chat_completion(**options)
            content = response["choices"][0]["message"]["content"]
            data = json.loads(content)
        except Exception as exc:
            config.log("generation failed (%s); using template" % (exc,))
            return None
        self._uses += 1
        return data if isinstance(data, dict) else None


def _as_text(payload):
    try:
        return json.dumps(payload, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(payload)
