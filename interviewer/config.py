"""Read-only configuration for the interviewer.

Nothing in this module has side effects beyond reading the environment.  The
model backend is chosen once per process:

``llama`` (default)
    The local CUDA build of ``llama-cpp-python``.  If the import, CUDA or the
    model file fails, ``interviewer.llm.runtime`` logs one line to stderr and
    degrades to ``template`` for the rest of the process.  It never raises.

``mock``
    Deterministic canned JSON per call kind.  Schema-valid, no model, no GPU.
    Used by the unit and harness tests.

``template``
    No LLM at all.  Deterministic templates and detectors only (DESIGN section
    10, "No GPU").
"""

import os

BACKENDS = ("llama", "mock", "template")
DEFAULT_BACKEND = "llama"

# Time limits.  The harness allows 600 s for start; our internal deadline leaves
# room for the verifier and process shutdown.
START_LIMIT_SECONDS = 600
START_DEADLINE_SECONDS = 540
CALL_DEADLINE_SECONDS = 16
SUGGEST_DEADLINE_SECONDS = 14
REPORT_DEADLINE_SECONDS = 15
RANK_DEADLINE_SECONDS = 60
GIT_TIMEOUT_SECONDS = 20

# Deterministic analysis caps (DESIGN section 4.4).
MAX_FILES_PER_REPO = 5000
MAX_FILE_BYTES = 512 * 1024
TREE_SITTER_ERROR_RATIO = 0.20
BLAME_FILE_CAP = 40

# Interview limits (mirroring harness/limits.py, read-only copies).
MAX_QUESTIONS = 10

# Model settings from models.lock.  The runtime reads models.lock for the
# authoritative values; these are the fallbacks used by the mock backend.
MODEL_RUNTIME = {
    "n_ctx": 16384,
    "n_batch": 512,
    "n_ubatch": 512,
    "n_gpu_layers": -1,
    # Turing sm_75 and greedy decoding are the reference target, so flash
    # attention is off by default.  INTERVIEWER_FLASH_ATTN=1 overrides it.
    "flash_attn": False,
    "kv_cache_type": "f16",
    "temperature": 0,
    "top_k": 1,
    "seed": 0,
}

# Token caps used by the prompt builders (DESIGN section 8.4).
TOKEN_CAPS = {
    "claims": 700,
    "jd_requirements": 300,
    "brief_summary": 200,
    "question_bank": 600,
}


def models_lock_path():
    """Path of ``models.lock`` next to the repository root."""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), "models.lock")


def backend():
    """The configured backend, validated against the closed set."""
    value = os.environ.get("INTERVIEWER_LLM_BACKEND", DEFAULT_BACKEND).strip().lower()
    if value not in BACKENDS:
        return DEFAULT_BACKEND
    return value


def mock_llm_enabled():
    """A fast CPU-test flag for the unit suite."""
    return backend() == "mock"


def log(message):
    """Write one warning line to stderr; never to stdout."""
    import sys

    sys.stderr.write("interviewer: %s\n" % message)
    sys.stderr.flush()
