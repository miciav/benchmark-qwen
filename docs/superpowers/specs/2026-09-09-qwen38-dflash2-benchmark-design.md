# Qwen3.8 DFlash2 Benchmark Design

## Goal

Extend the existing `~/benchmark-qwen` workspace with a reproducible SGLang
DFlash2 launcher and benchmark for one NVIDIA DGX Spark. The experiment should
determine whether this machine can approach the published 60–75 decode tok/s
range on code generation while preserving valid model output.

## Scope

Keep the existing vLLM benchmark and its results unchanged. Add a separate
SGLang/DFlash2 path that can start, inspect, benchmark, and stop the server.
The first iteration targets one local user and one request at a time; Claude
Code integration and multi-user throughput are outside this experiment.

## Runtime

- Hardware: one NVIDIA GB10 DGX Spark, aarch64, 128 GB unified memory.
- Container: the SGLang DFlash2 multi-architecture image pinned by immutable
  digest rather than a mutable tag.
- Target: Qwen3.8-27B NVFP4, with its Hugging Face revision pinned.
- Draft: Qwen3.8-27B DFlash2, with its Hugging Face revision pinned.
- Network: publish the OpenAI-compatible endpoint only on `127.0.0.1`.
- Cache: reuse `/home/michele/.cache/huggingface`; downloads remain available
  across runs and must not overwrite the existing vLLM results.
- Initial memory fraction: 0.85. A higher value is an explicit override after
  the baseline is stable, never an automatic fallback.

## Components

### `run-dflash2.sh`

A Bash entry point with five explicit commands:

- `start`: validate prerequisites, pull the pinned image if missing, start the
  container, wait for health, and verify from logs that DFLASH is active.
- `test`: run a deterministic short quality probe followed by the benchmark.
- `status`: show container state, health, loaded model, and DFlash log markers.
- `logs`: follow or print the server log.
- `stop`: stop and remove only the named DFlash2 container.

Environment variables may override port, cache location, memory fraction,
model revisions, and benchmark size. Defaults remain pinned and reproducible.
The script must refuse an occupied port, an invalid numeric setting, a missing
GPU/container runtime, or a conflicting container instead of stopping unrelated
processes.

### `dflash_bench.py`

A standard-library Python client for the local OpenAI-compatible endpoint. It
runs a warm-up, then several deterministic code-generation repetitions. It
records wall time, server-reported completion tokens, decode tok/s, TTFT when
available, output validity, and raw responses under a timestamped results
directory. The summary reports individual runs and the median.

Token rate is computed from actual completion tokens and elapsed generation
time. It must not count Server-Sent Events, because one DFlash2 event can carry
multiple tokens.

### Tests and documentation

`test_dflash_bench.py` covers metric calculation, malformed/missing usage data,
repetition detection, and summary aggregation without requiring a GPU. The
README gains exact commands, storage expectations, interpretation rules, and a
comparison with the existing vLLM/MTP measurements.

## Execution Flow

1. Validate Docker, NVIDIA runtime, free disk, port, cache directory, and input
   values without changing existing services.
2. Pull the digest-pinned container and public model snapshots as needed.
3. Start SGLang and wait with a bounded timeout.
4. Check health, model listing, and DFlash-specific initialization markers.
5. Generate a short code answer and reject empty, malformed, or obviously
   repetitive output.
6. Warm the server, run repeated code prompts, and save raw evidence.
7. Print median tok/s and compare it with the local vLLM baseline and the
   60–75 tok/s target band.
8. Leave the healthy server running until `stop` is requested, so the expensive
   model load is reusable.

## Failure Handling and Safety

- Never remove or stop containers other than the dedicated named container.
- Never delete model caches or previous benchmark results.
- Fail visibly when DFlash2 did not initialize; do not silently fall back to
  plain decoding, MTP, another checkpoint, or another quantization.
- Capture container logs and the exact image/model configuration on failures.
- Treat OOM, earlyoom termination, GPU driver errors, corrupt output, missing
  usage accounting, and an unreachable endpoint as failed qualification.
- Use bounded startup and request timeouts and preserve partial results.

## Success Criteria

The deployment qualifies only if all of the following hold:

1. SGLang reports the pinned Qwen3.8 target and initialized DFlash2 drafter.
2. The deterministic quality probe returns coherent code without sustained
   repetition.
3. Every measured request reports a positive completion-token count.
4. At least three measured repetitions complete successfully at concurrency 1.
5. The report contains raw responses, exact configuration, per-run rates, and a
   median decode rate.

Reaching 60 tok/s median is the performance target, not a promise. A lower valid
result remains useful: the evidence should distinguish model/runtime limits from
measurement errors or a disabled speculative path.

