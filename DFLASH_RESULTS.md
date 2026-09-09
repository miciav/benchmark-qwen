# DGX Spark DFlash2 qualification — 2026-09-09

The pinned deployment ran successfully at `MEM_FRACTION=0.80`. Median measured
decode throughput was **55.201530 tok/s**, below the **60 tok/s** target.
The basic response sanity gate passed all three runs; complete code correctness
was **not qualified**, because the required 512-token cap truncated every answer.

## Hardware and immutable deployment

- Host: `gx10-1b52`, NVIDIA GB10, aarch64 Linux `6.17.0-1032-nvidia`,
  121.6 GiB unified host memory, Docker `29.2.1`.
- NVIDIA driver `580.173.02` (`nvidia-smi` CUDA capability `13.0`).
- Image: `lmsysorg/sglang@sha256:00205b89f74691f76a0ffbd6846376d9323971930a5d59bf63a65dadc7d67927`.
- Installed SGLang: `0.0.0.dev1+g708f51e44.d20260909`;
  PyTorch: `2.15.0.dev20260818+cu134`, built with CUDA `13.4`.
- Target: `RadixArk/Qwen3.8-27B-NVFP4`, revision
  `319f741cce68d7914884900c138a1fbb70a42f30`.
- Draft: `maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal`, revision
  `bd7a934213c47a9e7ef69eef36bb3325f47fd1f1`.

The container is `qwen38-dflash2-benchmark`, labeled
`com.michele.benchmark=qwen38-dflash2`. It uses all GPUs, host IPC, the default
bridge network, `127.0.0.1:8888:30000`, and the persistent cache mount
`/home/michele/.cache/huggingface:/root/.cache/huggingface`.

Exact server command:

```bash
python3 -m sglang.launch_server \
  --host 0.0.0.0 --port 30000 \
  --model-path RadixArk/Qwen3.8-27B-NVFP4 \
  --revision 319f741cce68d7914884900c138a1fbb70a42f30 \
  --served-model-name qwen3.8-27b-dflash2 \
  --trust-remote-code --context-length 262144 \
  --mem-fraction-static 0.80 --attention-backend flashinfer \
  --chunked-prefill-size 8192 --kv-cache-dtype bf16 \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal \
  --speculative-draft-model-revision bd7a934213c47a9e7ef69eef36bb3325f47fd1f1 \
  --speculative-draft-model-quantization modelopt_fp4 \
  --speculative-num-draft-tokens 8 --max-running-requests 4 \
  --disable-prefill-cuda-graph
```

## Workload and measured rates

One sequential client, temperature 0, thinking disabled, streamed chat completions
with server-reported usage, 600-second request timeout. One 128-token warm-up
preceded three measured requests capped at 512 output tokens. Each measured
request had 71 prompt tokens; subsequent requests reused 64 cached prompt tokens.
The system prompt was `You are a precise coding assistant.` The user prompt was:

```text
Write a complete Python implementation of an immutable interval set supporting
union, intersection, difference, membership, and normalization. Include type
hints, docstrings, complexity notes, and executable unittest tests. Return only
one Python code block.
```

| Run | Completion tokens | Decode tok/s | End-to-end tok/s | TTFT seconds | Total seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 512 | 55.201530 | 52.158722 | 0.559202 | 9.816192 |
| 2 | 512 | 55.278301 | 54.306665 | 0.183807 | 9.427940 |
| 3 | 512 | 55.079433 | 54.121264 | 0.182727 | 9.460237 |
| Median | 512 | **55.201530** | **54.121264** | 0.183807 | 9.460237 |

Decode rate is `(completion_tokens - 1) / (total_elapsed_s - ttft_s)` using
client-observed streaming time through completion. End-to-end rate includes
prefill and transport: `completion_tokens / total_elapsed_s`. SSE event count
is not used as a token estimate. All responses ended with `[DONE]` and server
`finish_reason="length"`; raw usage, frames and timings were retained.

## DFlash and quality evidence

Independently inspected `summary.json`, all three run JSONs, and server logs.
Each run's rates recompute from its raw timings and server token counts, and
their median equals `55.20152982827275`. The pinned server logs contain:

```text
'speculative_algorithm': 'DFLASH'
Initialized DFLASH draft runner. attention_backend=flashinfer, model=DFlash2DraftModel, block_size=8, draft_window_size=None, compact_cache=False
```

The configuration marker is dictionary-form in this image. The launcher now
accepts that exact form as well as the older `speculative_algorithm='DFLASH'`
form, and still requires the independent initialized-draft marker.

The warm-up and three measured responses passed the client's basic gate:
positive server token counts, non-empty content, and no detected repetitive
tail. All three generated texts were identical and were plausible Python, but
they stop partway through an `Interval.union_with` implementation. They have
no closing code fence, complete interval-set implementation, or executable test
suite. The extracted partial Python parses, but that is not proof of correctness;
the shown class also assigns writable `start` and `end` attributes. The full
requested programming task was not completed within the fixed output budget.

## Host stability and 0.90 decision

Post-run health and model listing passed; the container remained running,
`OOMKilled=false`, with no server traceback/OOM observed in the retained logs.
Host memory was about 104 GiB used and 17 GiB available, with only 36 KiB swap
used. GPU temperature was 52°C after the run; the scheduler was listed at
91,146 MiB GPU memory. Docker reported 6.561 GiB container memory, which must
not be treated as total unified-memory consumption. Disk space remained 201 GB.

**0.90 was not attempted.** The 0.80 server already allocated capacity for
602,100 tokens. Measured requests had no queue, and logs rounded full-token
utilization to 0.00; there is no evidence of a capacity bottleneck. Increasing
the fraction would add roughly 12 GiB of static budget against only 17 GiB host
headroom, without demonstrated benefit for these short sequential requests.
This does not meet the required evidence of both safety and performance
relevance, especially given the upstream DGX OS earlyoom caution. This host
reported no `earlyoom.service`; no host service or memory policy was changed.

## Historical vLLM comparison and verdict

| Historical baseline | Decode tok/s | DFlash2 / baseline |
| --- | ---: | ---: |
| FP8 + MTP | 18.670861 | 2.9566× |
| NVFP4 + MTP | 16.722098 | 3.3011× |

Baseline evidence is the existing `summary.csv` under
`/home/michele/benchmark-qwen/results/20260908-084422-700ea6/` (FP8+MTP) and
`/home/michele/benchmark-qwen/results/20260908-135005-e6c728/` (NVFP4+MTP).
Those were `2048-cold` workloads with two requests and 256 output tokens;
the ratios are descriptive historical comparisons, not controlled speedups.

The real pinned DFlash2 deployment and basic throughput measurement passed.
The 60 tok/s target was **not reached** (median 55.20 tok/s, approximately 8.0%
below target). Complete code quality remains unqualified at the required token cap.

## Retained evidence and execution fixes

Raw benchmark directory:
`/home/michele/benchmark-qwen/.worktrees/qwen38-dflash2/results-dflash2/20260909T191134.681313Z/`
contains `config.json`, `run-01.json`, `run-02.json`, `run-03.json`, and
`summary.json`.

Preflight, image pull, exact failure logs, full server logs, container inspection,
regression red/green output, final tests, runtime state, and independent audit:
`/home/michele/benchmark-qwen/.worktrees/qwen38-dflash2/results-dflash2/qualification-evidence-20260909/`.
The latest launcher log is `.sglang-dflash2.log`. Runtime evidence is intentionally
git-ignored and retained locally. Caches, prior vLLM results, and unrelated
containers were preserved. The dedicated 0.80 server remains resident.

Two real launcher compatibility defects were reproduced, regression-tested,
and committed before measurement: Docker's default network inspected as
`bridge` (`3db0406`), and pinned SGLang's dictionary-format configuration log
(`632b35b`). Neither changed the image, model revisions, quantization, draft
token budget, serving flags, prompt, or measured output limit.
