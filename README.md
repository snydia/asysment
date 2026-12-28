# Evidence-First AI Technical Interviewer (`asysment`)

An offline-capable, evidence-grounded AI interviewer and candidate ranking system built on the seven-method interview protocol (`start`, `suggest`, `asked`, `record`, `notes`, `report`, `rank`).

**Core design rule:** Local LLM calls return bounded labels under JSON-Schema grammars; deterministic Python code computes every claim check, belief update, verdict, skill level, job-fit score, and candidate rank. Every non-`Inconclusive` verdict and non-null level must cite resolving repository evidence on committed `main` and (once answers exist) a verbatim raw answer quote, or it degrades conservatively to `Inconclusive` / `null`.

---

## Architecture Overview

```text
start(resume, repos, job_description, build_results, mode)
  ├─ Ingest & Sanitize   resume.txt, JD markdown, build logs/outputs, raw-offset injection map
  ├─ Forensic Analysis   read-only git plumbing on main, author identity match, tree-sitter AST,
  │                      artifact detectors, centrality ranking, structural/token code surprisal
  └─ Brief & Bank        deterministic + quote-guarded claim checks, BM25 JD relevance, anchored bank
          │
          ▼
Interview Loop (<= 10 questions; copilot or ai_only mode)
  ├─ suggest()           weighted EIG (authorship, level, job_fit, 3-way quirk term) + VoI / early stop
  ├─ asked(question)     records actual question asked (suggested or interviewer-authored)
  ├─ record(answer)      de-stylized proposition grading, span-gated answer keys, flagged-span masking,
  │                      denial filtering, 3-way Bayesian belief + calibrated negative channel
  └─ notes()             paired verified / contradicted / unclear live notes + manipulation signals
          │
          ▼
report() & rank()
  ├─ report()            ordered Inconclusive-first verdict ladder (Chow bounds), skills,
  │                      requirement-specific job fit, registered heuristics, final verifier pass
  └─ rank()              pure stateless lexicographic tuple over JD requirements & reports (no LLM)
```

### Modes & Operational Limits

| Constraint | Value | Source |
| --- | --- | --- |
| Interview modes | `copilot` (human interviewer) and `ai_only` (`question: null` ends interview) | `docs/PROTOCOL.md` |
| `start` limit | 600 s per candidate (process launch through reply) | `harness/limits.py` |
| `rank` limit | 600 s (fresh process, no prior `start`) | `harness/limits.py` |
| Turn calls (`suggest`, `asked`, `record`, `notes`, `report`) | 20 s each | `harness/limits.py` |
| Process exit after `report` / `rank` | 10 s | `harness/limits.py` |
| Question cap | At most 10 questions per interview | `interviewer/config.py` |
| Runtime network | None (`docker run --network none`); local pinned GGUF weights only | `docs/PROTOCOL.md` |

---

## Recorded Measurements

- **T4 GPU Smoke Gate & Latency Profile ([latency_report.md](latency_report.md), `Qwen3-8B-Q4_K_M.gguf`, Kaggle Tesla T4, CUDA 13.0, `llama-cpp-python==0.4.9+cu130`):**
  - **Smoke gates (6/6 passing):** load `2.239 s` (`<= 35 s`), prefill `981.969 tok/s` (`>= 800 tok/s`), decode `27.874 tok/s` (`>= 25 tok/s`), peak VRAM `7.065 GiB` (`<= 9.5 GiB`), `identical_greedy=1`, `prefix_reuse_ratio=0.013` (`<= 0.5`).
  - **10-turn interviews (`tests/scripts/ten_questions.json`):** `candidate_01` `115.028 s` (`start` `26.720 s`), `candidate_02` `125.185 s` (`start` `45.036 s`), worst single turn `11.645 s` (`< 20 s` limit), `rank` `0.009 s`; peak process RSS `5,170.6 MiB`, peak VRAM `7,235.0 MiB` (`7.065 GiB`).
- **Canonical M8b Ablation Protocol ([doc/ablations/ablation_report.md](doc/ablations/ablation_report.md), `--backend template`, 24 runs/strategy over 6 candidates × 4 scripted personas):**
  - **Accuracy / Calibration:** `accuracy=1.000000`, `author_recall=1.000000`, `false_accusation_rate=0.000000`, `missed_cheater_rate=0.000000`, `style_invariance_gap=0.000000`, `placeholder_hallucination_rate=0.000000`, `auc_separation=1.000000`.
  - **Posterior Separation:** Author personas (P1 fluent / P2 nervous) `0.978016` vs. non-author personas (P3 cheater `0.069138`, P4 injection `0.029312`; mean `0.049225`), mean turns `5.333333` vs. `10.000000` fixed script.
  - **Scope Note:** Template-backend ablations are deterministic synthetic proxies rather than LLM measurements. `doc/ablations/llama_t4_fast/` is an **archived pre-8b** 2-candidate T4 report (`tests/unit/test_m8_ablations.py` reads it). Full 72-interview T4 ablation and full end-to-end Kaggle notebook execution remain separate unverified items.

---

## Repository Layout

The repository contains 11 top-level folders alongside the root entry points and lock/delivery files:

| Path | Purpose |
| --- | --- |
| `bonus/` | Optional, isolated offline/GitHub candidate-sourcing CLI (`bonus/sourcing/`) and JD vagueness gate (`doc/bonus_sourcing.md`) |
| `candidates/` | Six sample candidate bundles (`resume.txt`, `resume.pdf`, git repo bundles, JD, build results) |
| `doc/` | Project design and delivery docs: `doc/DESIGN.md`, `doc/roadmap.md` (Milestones 1–8b), `doc/bonus_sourcing.md`, and `doc/ablations/` (including archived pre-8b `doc/ablations/llama_t4_fast/`) |
| `docs/` | Starter-kit protocol specs (`PROTOCOL.md`, `REPORT_FORMAT.md`, `REFERENCE.md`, `SAMPLES.md`) |
| `examples/` | Reference minimal copilot example, demo script, and sample run outputs |
| `harness/` | Evaluation harness (Python standard library only) |
| `interviewer/` | Core package: `api.py`, `config.py`, `heuristics.py`, `ingest/` (incl. raw-offset `sanitize.py`), `analysis/` (git plumbing, identity, forensics, tree-sitter AST, detectors, centrality, surprisal), `brief/`, `engine/` (3-way belief, calibrated negative channel, EIG + VoI policy, grader, notes), `evidence/`, `llm/`, `report/`, `ranking/`, `util/` |
| `ranking/` | Shared job description (`ranking/job_description.md`) used for cross-candidate ranking |
| `schemas/` | JSON Schemas for every protocol request/reply |
| `scripts/` | `t4_smoke_gate.py`, `profile_latency.py`, and `run_ablations.py` |
| `tests/` | `unit/` (M2–M8b + smoke-gate tests; `test_m8_ablations.py` reads `doc/ablations/llama_t4_fast/`), `red_team/` (injection, fairness, cheater-vs-author, masking, determinism), `fixtures/`, and `scripts/` |
| `copilot.py` | Public `Copilot` class (delegating to `interviewer.api.Session`) and JSON-lines stdio loop (`main()`) |
| `evidence_verifier.py` | Standalone offline CLI verifier (`ReferenceStore`) |
| `Dockerfile` | Pinned offline Docker image (**CUDA 12.4.1, `llama-cpp-python==0.4.9+cu124`**, Python 3.11.18) |
| `submission_kaggle.ipynb` | Kaggle T4 notebook aligned to Milestones 1–8b (**Kaggle Tesla T4, CUDA 13.0, `llama-cpp-python==0.4.9+cu130`**, Python 3.13) |
| `requirements.txt`, `requirements.lock`, `models.lock` | Pinned `tree-sitter` / `llama-cpp-python` versions and locked HuggingFace GGUF revisions, sizes, and SHA-256 checksums |
| `latency_report.md`, `latency_report.json` | Recorded T4 smoke-gate and 10-turn interview latency/memory profiles |

---

## Model & T4 Hardware Budget

Model pinning and decoding parameters live in `models.lock` and `interviewer/config.py`:

- **Primary model:** `Qwen/Qwen3-8B-GGUF` (`Qwen3-8B-Q4_K_M.gguf`, 5,027,783,488 bytes / 4.68 GiB, Apache-2.0, thinking disabled via `/no_think`)
- **Fallback model:** `Qwen/Qwen2.5-7B-Instruct-GGUF` (split Q4_K_M GGUF)
- **Last-resort CPU fallback:** Deterministic `template` backend (automatic degradation if `llama_cpp` or CUDA is unavailable; never fails or raises)
- **Runtime settings:** `llama-cpp-python==0.4.9`, `n_ctx=16384`, `n_batch=512`, `n_ubatch=512`, `n_gpu_layers=-1`, `flash_attn=False` (Turing `sm_75`), f16 KV cache, 256 MiB `LlamaRAMCache`, greedy decoding (`temperature=0`, `top_k=1`, `top_p=1.0`, `repeat_penalty=1.0`, `seed=0`) with KV state reset before generation.

---

## Requirements & Environment

- **Python:** 3.9+ (Docker image: Python 3.11.18, **CUDA 12.4.1, `llama-cpp-python==0.4.9+cu124`**; Kaggle notebook: Python 3.13, **Kaggle Tesla T4, CUDA 13.0, `llama-cpp-python==0.4.9+cu130`**)
- **`git`:** Required on `PATH` (used to unpack candidate bundles and run read-only plumbing on `main`)
- **OS:** Linux or macOS (including Kaggle, Colab, or WSL on Windows; running `python3 -m harness` directly in Windows PowerShell or Command Prompt is not supported)
- **Docker:** Optional, for containerized evaluation (`--gpus all` on GPU hosts)

Install Python dependencies:

```bash
pip install -r requirements.txt
```

On CPU-only machines without a CUDA toolchain, omit `llama-cpp-python` or select the deterministic template backend via environment variable:

```bash
export INTERVIEWER_LLM_BACKEND=template   # choices: llama (default), template, mock
export INTERVIEWER_MODEL_PATH=/path/to/Qwen3-8B-Q4_K_M.gguf
```

---

## Usage

### 1. Run via the Harness (Plain Python)

```bash
# Copilot mode on candidate_01 with the 10-question script
INTERVIEWER_LLM_BACKEND=template python3 -m harness run \
  --class copilot.py:Copilot \
  --candidate candidates/candidate_01 \
  --script tests/scripts/ten_questions.json

# AI-only mode (system ends the interview when ready via question: null)
INTERVIEWER_LLM_BACKEND=template python3 -m harness run \
  --class copilot.py:Copilot \
  --candidate candidates/candidate_01 \
  --mode ai_only

# Reproducibility check (two identical runs compared)
INTERVIEWER_LLM_BACKEND=template python3 -m harness repro \
  --class copilot.py:Copilot \
  --candidate candidates/candidate_01 \
  --script tests/scripts/ten_questions.json \
  --out runs/repro-01

# Validate an existing finished run folder
python3 -m harness check --run runs/repro-01/run1
```

### 2. Rank Multiple Candidates

All compared runs must use the same job description (for example `ranking/job_description.md`):

```bash
INTERVIEWER_LLM_BACKEND=template python3 -m harness run \
  --class copilot.py:Copilot \
  --candidate candidates/candidate_01 \
  --job-description ranking/job_description.md \
  --script tests/scripts/ten_questions.json \
  --out runs/rank-01

INTERVIEWER_LLM_BACKEND=template python3 -m harness run \
  --class copilot.py:Copilot \
  --candidate candidates/candidate_03 \
  --job-description ranking/job_description.md \
  --script tests/scripts/ten_questions.json \
  --out runs/rank-03

python3 -m harness rank \
  --class copilot.py:Copilot \
  --runs runs/rank-01 runs/rank-03 \
  --out runs/ranking
```

### 3. Docker Container (`Dockerfile`)

Target environment: **CUDA 12.4.1, `llama-cpp-python==0.4.9+cu124`** (Python 3.11.18). The root `Dockerfile` pins NVIDIA CUDA 12.4.1 runtime and Python 3.11.18 base digests, installs pinned `tree-sitter` packages and the `llama-cpp-python==0.4.9+cu124` wheel, downloads `Qwen3-8B-Q4_K_M.gguf` at its pinned revision, verifies exact byte size and SHA-256 against `models.lock`, and configures `safe.directory=*`:

```bash
docker build -t submission .

# With a GPU
python3 -m harness run --docker-image submission --gpus all --script examples/scripts/demo_script.json

# Without a GPU (CPU fallback inside container)
python3 -m harness run --docker-image submission --script examples/scripts/demo_script.json

# Direct stdio mode during local development
python3 -m harness run --cmd "python3 copilot.py" --script examples/scripts/demo_script.json
```

### 4. Kaggle T4 Notebook (`submission_kaggle.ipynb`)

Target environment: **Kaggle Tesla T4, CUDA 13.0, `llama-cpp-python==0.4.9+cu130`** (Python 3.13), aligned to Milestones 1–8b.

1. Attach the repository folder as a Kaggle dataset (or set `STARTER_KIT_DIR` / `STARTER_KIT_URL`).
2. Upload `submission_kaggle.ipynb` and select a **T4 GPU** accelerator.
3. Run all cells top-to-bottom. Only Step 1 uses the network (to install pinned `cp313`/`cu130` dependencies and verify `Qwen3-8B-Q4_K_M.gguf` against `models.lock`). The final cell executes `run(AIInterviewerCopilot())` driven by `HARNESS_*` environment variables (including `HARNESS_RANK_RUNS` for ranking).

### 5. Standalone Evidence Verifier (`evidence_verifier.py`)

Re-check any saved reply JSON offline against a finished harness run folder:

```bash
python3 evidence_verifier.py --run runs/rank-01 --kind report --file runs/rank-01/report.json
```

---

## Testing, Benchmarking & Ablations

### Automated Test Suites

Run the offline unit, red-team, and isolated sourcing test suites with warnings treated as errors:

```bash
INTERVIEWER_LLM_BACKEND=template python3 -m pytest -q -W error tests/unit tests/red_team bonus/sourcing/tests
```

### T4 Smoke Gate, Latency Profiler & Ablation Suite

```bash
# Verify GPU offload, load time, prefill/decode throughput, VRAM, greedy identity, and KV prefix reuse
python3 scripts/t4_smoke_gate.py --model /path/to/Qwen3-8B-Q4_K_M.gguf

# Profile 10-turn interviews + rank memory/latency (writes latency_report.md / latency_report.json)
python3 scripts/profile_latency.py

# Reproduce the canonical 4-persona x 6-candidate template ablation report (24 runs/strategy)
python3 scripts/run_ablations.py --backend template --out-dir doc/ablations

# Fast 2-candidate GPU ablation run
python3 scripts/run_ablations.py --backend llama --model /path/to/Qwen3-8B-Q4_K_M.gguf --fast --out-dir runs/abl-fast
```

---

## Bonus: Isolated Candidate Sourcing (`bonus/sourcing/`)

An optional, standalone screening CLI that never imports from (and is never imported by) `interviewer/`, `harness/`, `ranking/`, `scripts/`, or `copilot.py`. See [doc/bonus_sourcing.md](doc/bonus_sourcing.md) for boundaries, rate-limit handling, and verification rules.

```bash
# Check or refuse a job description
python3 -m bonus.sourcing.cli jd --jd bonus/sourcing/fixtures/jd_senior_python.md --json

# Run deterministic offline sourcing against synthetic pool
python3 -m bonus.sourcing.cli source --jd bonus/sourcing/fixtures/jd_senior_python.md \
  --offline bonus/sourcing/fixtures/pool.json --limit 5 --json

# Run isolated sourcing unit tests
python3 -m pytest -q bonus/sourcing/tests
```

---

## Further Documentation

| Document | Contents |
| --- | --- |
| [doc/DESIGN.md](doc/DESIGN.md) | Full system architecture, data model, heuristics registry, M6–M8b design rules, and ablation details |
| [doc/roadmap.md](doc/roadmap.md) | Milestone 1–8b delivery summary, T4 VRAM/latency budgets, and risk mitigations |
| [doc/bonus_sourcing.md](doc/bonus_sourcing.md) | Isolated sourcing pipeline, GitHub API boundaries, and evidence locators |
| [docs/PROTOCOL.md](docs/PROTOCOL.md) | Seven-method harness protocol, interview modes, and ranking contract |
| [docs/REPORT_FORMAT.md](docs/REPORT_FORMAT.md) | JSON reply schemas, evidence types, and pairing rules |
| [docs/REFERENCE.md](docs/REFERENCE.md) | Harness CLI options, `repro`, `check`, output files, and packaging rules |
| [docs/SAMPLES.md](docs/SAMPLES.md) | Sample candidate bundles and structure |
