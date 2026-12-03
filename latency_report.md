# Latency and memory profile

- **Measurement kind:** T4 GPU measurement
- **Backend actually used:** llama (configured: `llama`)
- **Model:** Qwen3-8B-Q4_K_M.gguf (present on this host: yes)
- **Not a T4 measurement:** no
- **Generated (UTC):** 2026-12-03T01:20:11Z
- **Command:** `python3 scripts/profile_latency.py`

## Host and backend

| Field | Value |
| --- | --- |
| host | c86e182be835 |
| platform | Linux-6.18.55+-x86_64-with-glibc2.39 |
| python | 3.13.16 |
| cpu count | 4 |
| configured backend | llama |
| effective LLM backend | llama |
| llama_cpp importable | yes |
| CUDA GPU offload | yes |
| GPU memory readable | yes |

## Model

| Field | Value |
| --- | --- |
| repo | Qwen/Qwen3-8B-GGUF |
| revision | 7c41481f57cb95916b40956ab2f0b139b296d974 |
| file | Qwen3-8B-Q4_K_M.gguf |
| expected size | 5027783488 bytes |
| expected sha256 | d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785 |
| local path | /tmp/Qwen3-8B-Q4_K_M.gguf |
| file present | yes |
| actual size | 5027783488 bytes |

## T4 smoke gate (`scripts/t4_smoke_gate.py`)

Exit code: 3. Measurement: false.

Not run: CUDA is not visible to llama-cpp-python

| Gate | Target | Observed | Result |
| --- | --- | --- | --- |
| (gate not run) | - | CUDA is not visible to llama-cpp-python | not run |

## Interview calls

The `Peak RAM MiB` and `Peak VRAM MiB` columns are process/host high-water marks observed by the end of each call, not per-call allocations. `Pass/fail` compares the call's wall-clock time with the harness limit.

### candidate_01 (exit code 0, 0 problem(s), total 81.310 s)

| Call | Wall-clock s | Limit s | Peak RAM MiB | Peak VRAM MiB | Pass/fail |
| --- | ---: | ---: | ---: | ---: | --- |
| start | 2.685 | 600.000 | 333.100 | 7231.000 | pass |
| suggest | 0.041 | 20.000 | 346.000 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 346.100 | 7231.000 | pass |
| record | 8.591 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.009 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.033 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 6.179 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.012 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.032 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 6.189 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.016 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.029 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 7.698 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.018 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.027 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 8.301 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.021 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.030 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 8.053 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.027 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.021 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 8.359 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.027 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.023 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 10.900 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.032 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.010 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 6.352 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.031 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.015 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 7.195 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.037 | 20.000 | 5168.600 | 7231.000 | pass |
| report | 0.066 | 20.000 | 5168.600 | 7231.000 | pass |

### candidate_02 (exit code 0, 0 problem(s), total 84.633 s)

| Call | Wall-clock s | Limit s | Peak RAM MiB | Peak VRAM MiB | Pass/fail |
| --- | ---: | ---: | ---: | ---: | --- |
| start | 0.764 | 600.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.041 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 8.029 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.006 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.037 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 7.592 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.009 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.037 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 8.365 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.011 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.034 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 8.494 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.013 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.026 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 8.934 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.014 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.029 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 8.810 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.017 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.033 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 8.316 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.021 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.026 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 10.610 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.025 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.017 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 7.352 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.033 | 20.000 | 5168.600 | 7231.000 | pass |
| suggest | 0.017 | 20.000 | 5168.600 | 7231.000 | pass |
| asked | 0.000 | 20.000 | 5168.600 | 7231.000 | pass |
| record | 6.577 | 20.000 | 5168.600 | 7231.000 | pass |
| notes | 0.033 | 20.000 | 5168.600 | 7231.000 | pass |
| report | 0.062 | 20.000 | 5168.600 | 7231.000 | pass |

## Ranking

Rank over 2 finished reports (exit code 0). Total time: 0.010 s.

| Call | Wall-clock s | Limit s | Peak RAM MiB | Peak VRAM MiB | Pass/fail |
| --- | ---: | ---: | ---: | ---: | --- |
| rank | 0.005 | 600.000 | 5168.600 | 7231.000 | pass |

## Totals

| Item | Value |
| --- | ---: |
| Interview 1 total | 81.310 s |
| Interview 2 total | 84.633 s |
| Rank total | 0.010 s |
| Process peak RAM | 5168.600 MiB |
| Peak VRAM observed | 7231.000 MiB |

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

- Nothing in this list: a GPU backend was used.
