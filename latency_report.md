# Latency and memory profile

- **Measurement kind:** CPU/template-mode measurement - NOT a T4 measurement
- **Backend actually used:** template (configured: `template`)
- **Model:** Qwen3-8B-Q4_K_M.gguf (present on this host: no)
- **Not a T4 measurement:** yes - CPU/template backend, no GPU model
- **Generated (UTC):** 2026-12-03T00:48:49Z
- **Command:** `python3 scripts/profile_latency.py`

> No GPU/CUDA backend was used for this run. The wall-clock and RAM numbers below come from the deterministic `template` backend on a CPU-only host. They are real measurements of this host, but they are **not** a T4 or GGUF measurement. VRAM and GGUF throughput could not be measured here.

## Host and backend

| Field | Value |
| --- | --- |
| host | ip-10-10-79-157 |
| platform | Linux-7.0.0-1010-aws-x86_64-with-glibc2.39 |
| python | 3.12.3 |
| cpu count | 4 |
| configured backend | template |
| effective LLM backend | template |
| llama_cpp importable | no |
| CUDA GPU offload | n/a |
| GPU memory readable | no |

## Model

| Field | Value |
| --- | --- |
| repo | Qwen/Qwen3-8B-GGUF |
| revision | 7c41481f57cb95916b40956ab2f0b139b296d974 |
| file | Qwen3-8B-Q4_K_M.gguf |
| expected size | 5027783488 bytes |
| expected sha256 | d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785 |
| local path | n/a |
| file present | no |
| actual size | n/a |

No GGUF model file is present on this host, so no model load or model-backed latency was measured. Set `INTERVIEWER_MODEL_PATH` to a verified model file to measure it.

## T4 smoke gate (`scripts/t4_smoke_gate.py`)

Exit code: 3. Measurement: false.

Not run: llama backend unavailable: No module named 'llama_cpp'

| Gate | Target | Observed | Result |
| --- | --- | --- | --- |
| (gate not run) | - | llama backend unavailable: No module named 'llama_cpp' | not run |

## Interview calls

The `Peak RAM MiB` and `Peak VRAM MiB` columns are process/host high-water marks observed by the end of each call, not per-call allocations. `Pass/fail` compares the call's wall-clock time with the harness limit.

### candidate_01 (exit code 0, 0 problem(s), total 0.632 s)

| Call | Wall-clock s | Limit s | Peak RAM MiB | Peak VRAM MiB | Pass/fail |
| --- | ---: | ---: | ---: | ---: | --- |
| start | 0.335 | 600.000 | 25.500 | n/a | pass |
| suggest | 0.013 | 20.000 | 25.500 | n/a | pass |
| asked | 0.000 | 20.000 | 25.500 | n/a | pass |
| record | 0.000 | 20.000 | 25.500 | n/a | pass |
| notes | 0.003 | 20.000 | 25.500 | n/a | pass |
| suggest | 0.013 | 20.000 | 25.500 | n/a | pass |
| asked | 0.000 | 20.000 | 25.500 | n/a | pass |
| record | 0.000 | 20.000 | 25.500 | n/a | pass |
| notes | 0.004 | 20.000 | 25.500 | n/a | pass |
| suggest | 0.011 | 20.000 | 25.500 | n/a | pass |
| asked | 0.000 | 20.000 | 25.500 | n/a | pass |
| record | 0.000 | 20.000 | 25.500 | n/a | pass |
| notes | 0.005 | 20.000 | 25.500 | n/a | pass |
| suggest | 0.011 | 20.000 | 25.500 | n/a | pass |
| asked | 0.000 | 20.000 | 25.500 | n/a | pass |
| record | 0.000 | 20.000 | 25.500 | n/a | pass |
| notes | 0.007 | 20.000 | 25.500 | n/a | pass |
| suggest | 0.010 | 20.000 | 25.500 | n/a | pass |
| asked | 0.000 | 20.000 | 25.500 | n/a | pass |
| record | 0.000 | 20.000 | 25.500 | n/a | pass |
| notes | 0.007 | 20.000 | 25.500 | n/a | pass |
| suggest | 0.010 | 20.000 | 25.500 | n/a | pass |
| asked | 0.000 | 20.000 | 25.500 | n/a | pass |
| record | 0.000 | 20.000 | 25.500 | n/a | pass |
| notes | 0.009 | 20.000 | 25.500 | n/a | pass |
| suggest | 0.007 | 20.000 | 25.500 | n/a | pass |
| asked | 0.000 | 20.000 | 25.500 | n/a | pass |
| record | 0.000 | 20.000 | 25.500 | n/a | pass |
| notes | 0.010 | 20.000 | 25.500 | n/a | pass |
| suggest | 0.008 | 20.000 | 25.500 | n/a | pass |
| asked | 0.000 | 20.000 | 25.500 | n/a | pass |
| record | 0.000 | 20.000 | 25.500 | n/a | pass |
| notes | 0.011 | 20.000 | 25.500 | n/a | pass |
| suggest | 0.004 | 20.000 | 25.500 | n/a | pass |
| asked | 0.000 | 20.000 | 25.500 | n/a | pass |
| record | 0.000 | 20.000 | 25.500 | n/a | pass |
| notes | 0.011 | 20.000 | 25.500 | n/a | pass |
| suggest | 0.005 | 20.000 | 25.500 | n/a | pass |
| asked | 0.000 | 20.000 | 25.500 | n/a | pass |
| record | 0.000 | 20.000 | 25.500 | n/a | pass |
| notes | 0.012 | 20.000 | 25.500 | n/a | pass |
| report | 0.008 | 20.000 | 25.500 | n/a | pass |

### candidate_02 (exit code 0, 0 problem(s), total 0.594 s)

| Call | Wall-clock s | Limit s | Peak RAM MiB | Peak VRAM MiB | Pass/fail |
| --- | ---: | ---: | ---: | ---: | --- |
| start | 0.305 | 600.000 | 26.700 | n/a | pass |
| suggest | 0.014 | 20.000 | 26.700 | n/a | pass |
| asked | 0.000 | 20.000 | 26.700 | n/a | pass |
| record | 0.000 | 20.000 | 26.700 | n/a | pass |
| notes | 0.002 | 20.000 | 26.700 | n/a | pass |
| suggest | 0.014 | 20.000 | 26.700 | n/a | pass |
| asked | 0.000 | 20.000 | 26.700 | n/a | pass |
| record | 0.000 | 20.000 | 26.700 | n/a | pass |
| notes | 0.003 | 20.000 | 26.700 | n/a | pass |
| suggest | 0.012 | 20.000 | 26.700 | n/a | pass |
| asked | 0.000 | 20.000 | 26.700 | n/a | pass |
| record | 0.000 | 20.000 | 26.700 | n/a | pass |
| notes | 0.004 | 20.000 | 26.700 | n/a | pass |
| suggest | 0.011 | 20.000 | 26.700 | n/a | pass |
| asked | 0.000 | 20.000 | 26.700 | n/a | pass |
| record | 0.000 | 20.000 | 26.700 | n/a | pass |
| notes | 0.005 | 20.000 | 26.700 | n/a | pass |
| suggest | 0.009 | 20.000 | 26.700 | n/a | pass |
| asked | 0.000 | 20.000 | 26.700 | n/a | pass |
| record | 0.000 | 20.000 | 26.700 | n/a | pass |
| notes | 0.005 | 20.000 | 26.700 | n/a | pass |
| suggest | 0.010 | 20.000 | 26.700 | n/a | pass |
| asked | 0.000 | 20.000 | 26.700 | n/a | pass |
| record | 0.000 | 20.000 | 26.700 | n/a | pass |
| notes | 0.006 | 20.000 | 26.700 | n/a | pass |
| suggest | 0.011 | 20.000 | 26.700 | n/a | pass |
| asked | 0.000 | 20.000 | 26.700 | n/a | pass |
| record | 0.000 | 20.000 | 26.700 | n/a | pass |
| notes | 0.009 | 20.000 | 26.700 | n/a | pass |
| suggest | 0.011 | 20.000 | 26.700 | n/a | pass |
| asked | 0.000 | 20.000 | 26.700 | n/a | pass |
| record | 0.000 | 20.000 | 26.700 | n/a | pass |
| notes | 0.010 | 20.000 | 26.700 | n/a | pass |
| suggest | 0.007 | 20.000 | 26.700 | n/a | pass |
| asked | 0.000 | 20.000 | 26.700 | n/a | pass |
| record | 0.000 | 20.000 | 26.700 | n/a | pass |
| notes | 0.011 | 20.000 | 26.700 | n/a | pass |
| suggest | 0.006 | 20.000 | 26.700 | n/a | pass |
| asked | 0.000 | 20.000 | 26.700 | n/a | pass |
| record | 0.000 | 20.000 | 26.700 | n/a | pass |
| notes | 0.011 | 20.000 | 26.700 | n/a | pass |
| report | 0.002 | 20.000 | 26.700 | n/a | pass |

## Ranking

Rank over 2 finished reports (exit code 0). Total time: 0.004 s.

| Call | Wall-clock s | Limit s | Peak RAM MiB | Peak VRAM MiB | Pass/fail |
| --- | ---: | ---: | ---: | ---: | --- |
| rank | 0.001 | 600.000 | 26.900 | n/a | pass |

## Totals

| Item | Value |
| --- | ---: |
| Interview 1 total | 0.632 s |
| Interview 2 total | 0.594 s |
| Rank total | 0.004 s |
| Process peak RAM | 26.800 MiB |
| Peak VRAM observed | n/a MiB |

## User-supplied T4 measurement (not measured by this profiler)

These values were recorded by the user on a Kaggle T4 host and are copied from `doc/DESIGN.md` section 8.3. They are shown for reference only. They are **not** output of this host or this script.

| Gate | Target | Observed | Result |
| --- | --- | --- | --- |
| `load_seconds` | <= 35 s | 2.066 s | pass |
| `prefill_tokens_per_second` | >= 800 tok/s | 938.9 tok/s | pass |
| `decode_tokens_per_second` | >= 25 tok/s | 34.07 tok/s | pass |
| `peak_vram_gib` | <= 9.5 GiB | 7.065 GiB | pass |
| `identical_greedy` | 1/1 | 0/1 | fail |
| `prefix_reuse_ratio` | <= 0.5 | 1.009 | fail |

## What could not be measured here

- GPU VRAM (`nvidia-smi`/`pynvml` unavailable or no GPU).
- GGUF load time, prefill/decode throughput and greedy determinism.
- `llama-cpp-python` CUDA offload behavior.
- Model-dependent per-call latency: the template backend does the same deterministic work without a model.
