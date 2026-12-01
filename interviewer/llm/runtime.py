"""Local model runtime (DESIGN section 10).

The default backend is the real local GPU pipeline.  On a machine without
``llama_cpp`` or CUDA the first load logs one line to stderr and the process
continues in ``template`` mode.  Loading never raises.
"""

import copy
import hashlib
import json
import os

from .. import config
from . import prompts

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


def load_lock(path=None):
    path = path or config.models_lock_path()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def _head_tail_digest(path, chunk=64 * 1024 * 1024):
    """SHA-256 of the first and last 64 MiB, used as a fast file fingerprint."""
    size = os.path.getsize(path)
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        digest.update(handle.read(min(chunk, size)))
        if size > chunk:
            handle.seek(max(0, size - chunk))
            digest.update(handle.read(min(chunk, size)))
    return digest.hexdigest()


def _check_model(path, record, log):
    try:
        size = os.path.getsize(path)
    except OSError:
        log("model file not found at %s; using template" % path)
        return False
    expected = record.get("size")
    if expected is not None and size != expected:
        log("model size mismatch (%d != %d); using template" % (size, expected))
        return False
    if os.environ.get("INTERVIEWER_VERIFY_MODEL_HASH") == "1":
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != record.get("sha256"):
            log("model sha256 mismatch; using template")
            return False
    else:
        record.setdefault("head_tail_sha256", _head_tail_digest(path))
    return True


class LLM(object):
    def __init__(self, backend, model=None, lock=None):
        self.backend = backend
        self._model = model
        self._lock = lock or {}
        self._uses = 0

    @classmethod
    def load(cls, lock=None):
        data = lock if isinstance(lock, dict) else load_lock(lock)
        backend = config.backend()
        if backend == "mock":
            return cls("mock", None, data)
        if backend != "llama":
            return cls("template", None, data)

        try:
            import llama_cpp
        except Exception as exc:  # ImportError, OSError from a broken wheel
            config.log("llama backend unavailable (%s); using template" % (exc,))
            return cls("template", None, data)

        primary = data.get("primary") or {}
        path = os.environ.get("INTERVIEWER_MODEL_PATH") or primary.get("path")
        if not path:
            config.log("no local GGUF path configured; using template")
            return cls("template", None, data)
        if not _check_model(path, primary, config.log):
            return cls("template", None, data)
        runtime = dict(config.MODEL_RUNTIME)
        try:
            model = llama_cpp.Llama(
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
            return cls("template", None, data)
        return cls("llama", model, data)

    def reset(self):
        self._uses = 0

    def generate(self, kind, payload, deadline=None):
        """Return one dict or ``None`` when the caller must use a template."""
        if deadline is not None and deadline.expired():
            return None
        if self.backend == "template":
            return None
        if self.backend == "mock":
            return copy.deepcopy(_MOCK.get(kind, {}))
        if self._model is None:
            return None
        system, user = prompts.envelope(kind, _as_text(payload))
        runtime = config.MODEL_RUNTIME
        try:
            response = self._model.create_chat_completion(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=runtime.get("temperature", 0.0),
                top_k=runtime.get("top_k", 1),
                seed=runtime.get("seed", 0),
                max_tokens=_MAX_TOKENS.get(kind, 384),
            )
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
