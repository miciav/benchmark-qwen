# Qwen3.8 DFlash2 Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add and execute a reproducible SGLang/DFlash2 benchmark that determines whether this DGX Spark can reach 60 decode tok/s on code generation.

**Architecture:** A Bash lifecycle wrapper owns one narrowly named Docker container and delegates measurements to a standard-library Python client. The client calls the local OpenAI-compatible API, validates output and server token accounting, and writes immutable timestamped evidence beside the existing vLLM results.

**Tech Stack:** Bash 5, Python 3.12 standard library, `unittest`, Docker with NVIDIA Container Toolkit, SGLang OpenAI-compatible HTTP API.

**Spec:** `docs/superpowers/specs/2026-09-09-qwen38-dflash2-benchmark-design.md`

## Global Constraints

- Preserve every existing vLLM script, log, and result.
- Bind the model API only to `127.0.0.1`.
- Use image `lmsysorg/sglang@sha256:00205b89f74691f76a0ffbd6846376d9323971930a5d59bf63a65dadc7d67927`.
- Use target `RadixArk/Qwen3.8-27B-NVFP4` revision `319f741cce68d7914884900c138a1fbb70a42f30`.
- Use draft `maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal` revision `bd7a934213c47a9e7ef69eef36bb3325f47fd1f1`.
- Start at `--mem-fraction-static 0.80`; never raise it or change decoding method silently.
- Measure concurrency 1 from server-reported completion tokens, never from SSE event count.
- Keep the healthy server running after the benchmark until the explicit `stop` command.

---

### Task 1: Pure benchmark metrics and output qualification

**Files:**
- Create: `dflash_bench.py`
- Create: `test_dflash_bench.py`

**Interfaces:**
- Produces: `is_repetitive(text: str) -> bool`
- Produces: `qualify_response(payload: dict, elapsed_s: float) -> dict`
- Produces: `summarize_runs(runs: list[dict]) -> dict`
- Produces: `write_json(path: pathlib.Path, value: object) -> None`

- [ ] **Step 1: Write failing tests for response qualification**

```python
class MetricTests(unittest.TestCase):
    def test_qualify_response_uses_server_completion_tokens(self):
        payload = {
            "choices": [{"message": {"content": "def add(a, b):\n    return a + b"}}],
            "usage": {"completion_tokens": 120, "prompt_tokens": 40},
        }
        run = dflash_bench.qualify_response(payload, 2.0)
        self.assertEqual(run["completion_tokens"], 120)
        self.assertEqual(run["decode_tok_s"], 60.0)
        self.assertTrue(run["valid"])

    def test_qualify_response_rejects_missing_usage(self):
        payload = {"choices": [{"message": {"content": "valid text"}}]}
        with self.assertRaisesRegex(ValueError, "completion_tokens"):
            dflash_bench.qualify_response(payload, 1.0)

    def test_qualify_response_rejects_empty_or_repetitive_output(self):
        for text in ("", "abc123 " * 200):
            payload = {
                "choices": [{"message": {"content": text}}],
                "usage": {"completion_tokens": 100},
            }
            with self.assertRaises(ValueError):
                dflash_bench.qualify_response(payload, 2.0)
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `python3 -m unittest -v test_dflash_bench.py`

Expected: FAIL because `dflash_bench` does not exist.

- [ ] **Step 3: Implement the minimum pure functions**

```python
def is_repetitive(text: str) -> bool:
    normalized = " ".join(text.split())
    if len(normalized) < 256:
        return False
    for width in (8, 16, 32, 64):
        tail = normalized[-width:]
        if tail and normalized.count(tail) >= 8:
            return True
    return False


def qualify_response(payload: dict, elapsed_s: float) -> dict:
    if elapsed_s <= 0:
        raise ValueError("elapsed time must be positive")
    usage = payload.get("usage") or {}
    tokens = usage.get("completion_tokens")
    if not isinstance(tokens, int) or tokens <= 0:
        raise ValueError("positive completion_tokens required")
    choices = payload.get("choices") or []
    content = choices[0].get("message", {}).get("content", "") if choices else ""
    if not isinstance(content, str) or not content.strip():
        raise ValueError("non-empty generated content required")
    if is_repetitive(content):
        raise ValueError("repetitive generated content")
    return {
        "completion_tokens": tokens,
        "prompt_tokens": usage.get("prompt_tokens"),
        "elapsed_s": elapsed_s,
        "decode_tok_s": tokens / elapsed_s,
        "valid": True,
        "content": content,
    }
```

Implement `summarize_runs` using `statistics.median`; reject an empty list or any invalid run. Implement `write_json` with UTF-8, indentation, and a trailing newline.

- [ ] **Step 4: Run tests and verify GREEN**

Run: `python3 -m unittest -v test_dflash_bench.py`

Expected: all metric tests PASS.

- [ ] **Step 5: Commit the metric core**

```bash
git add dflash_bench.py test_dflash_bench.py
git -c user.name=Codex -c user.email=codex@local commit -m "test: define DFlash benchmark metrics"
```

---

### Task 2: HTTP benchmark runner and persistent evidence

**Files:**
- Modify: `dflash_bench.py`
- Modify: `test_dflash_bench.py`

**Interfaces:**
- Consumes: `qualify_response`, `summarize_runs`, and `write_json` from Task 1.
- Produces: `request_completion(base_url: str, model: str, prompt: str, max_tokens: int, timeout_s: int) -> tuple[dict, float]`
- Produces: `run_benchmark(base_url: str, model: str, repeats: int, max_tokens: int, output_dir: pathlib.Path) -> dict`
- Produces CLI flags `--base-url`, `--model`, `--repeats`, `--max-tokens`, `--timeout`, and `--results`.

- [ ] **Step 1: Add a failing end-to-end client test against a local HTTP server**

Create a `ThreadingHTTPServer` fixture in the test file. Its handler accepts
`POST /v1/chat/completions`, stores request bodies, and returns a deterministic
JSON response with coherent Python code and positive `usage` counters. Assert
that `run_benchmark` sends one warm-up plus three measured requests, writes
`run-01.json` through `run-03.json`, and writes `summary.json` whose median is
the median of those three measured rates.

- [ ] **Step 2: Run the focused test and verify RED**

Run: `python3 -m unittest -v test_dflash_bench.HttpBenchmarkTests`

Expected: FAIL because `run_benchmark` is not defined.

- [ ] **Step 3: Implement the HTTP and CLI flow**

Use `urllib.request.Request` with JSON body:

```python
{
    "model": model,
    "messages": [
        {"role": "system", "content": "You are a precise coding assistant."},
        {"role": "user", "content": prompt},
    ],
    "temperature": 0,
    "max_tokens": max_tokens,
    "stream": False,
}
```

Use `time.monotonic()` around `urlopen`. Run an unrecorded 128-token warm-up,
then the requested measured repetitions with this fixed prompt:

```text
Write a complete Python implementation of an immutable interval set supporting
union, intersection, difference, membership, and normalization. Include type
hints, docstrings, complexity notes, and executable unittest tests. Return only
one Python code block.
```

For every measured call, persist the raw payload plus qualified metrics before
starting the next call. Persist `config.json` before warm-up and `summary.json`
after aggregation. Return a non-zero CLI exit status on HTTP, JSON, usage, or
quality failure while leaving completed artifacts in place.

- [ ] **Step 4: Run the whole Python suite and verify GREEN**

Run: `python3 -m unittest -v test_dflash_bench.py test_bench.py`

Expected: all new and existing tests PASS.

- [ ] **Step 5: Commit the benchmark runner**

```bash
git add dflash_bench.py test_dflash_bench.py
git -c user.name=Codex -c user.email=codex@local commit -m "feat: add DFlash HTTP benchmark runner"
```

---

### Task 3: Safe SGLang/DFlash2 lifecycle wrapper

**Files:**
- Create: `run-dflash2.sh`
- Create: `test_run_dflash2.py`
- Create: `.gitignore`

**Interfaces:**
- Consumes: `dflash_bench.py` CLI from Task 2.
- Produces: `./run-dflash2.sh start|test|status|logs|stop`.
- Default endpoint: `http://127.0.0.1:8888`.
- Dedicated container: `qwen38-dflash2-benchmark`.

- [ ] **Step 1: Write failing launcher contract tests**

Use `subprocess.run` to verify:

```python
def test_unknown_command_fails_without_docker(self):
    result = subprocess.run([SCRIPT, "unknown"], text=True, capture_output=True)
    self.assertNotEqual(result.returncode, 0)
    self.assertIn("start|test|status|logs|stop", result.stderr)

def test_invalid_memory_fraction_fails_before_docker(self):
    env = {**os.environ, "MEM_FRACTION": "1.5"}
    result = subprocess.run([SCRIPT, "start"], env=env, text=True, capture_output=True)
    self.assertNotEqual(result.returncode, 0)
    self.assertIn("MEM_FRACTION", result.stderr)
```

Also assert `bash -n run-dflash2.sh` succeeds once the file exists.

- [ ] **Step 2: Run launcher tests and verify RED**

Run: `python3 -m unittest -v test_run_dflash2.py`

Expected: FAIL because `run-dflash2.sh` does not exist.

- [ ] **Step 3: Implement argument and prerequisite validation**

The script uses `set -Eeuo pipefail`, resolves its own directory, validates
positive integer settings and `0 < MEM_FRACTION < 1`, checks the exact requested
command before checking Docker, and refuses a non-DFlash container with the
dedicated name. Add `__pycache__/`, `.sglang-dflash2.log`, and
`results-dflash2/` to `.gitignore`; do not ignore existing vLLM evidence.

- [ ] **Step 4: Run launcher tests and verify GREEN**

Run: `python3 -m unittest -v test_run_dflash2.py`

Expected: all launcher contract tests PASS.

- [ ] **Step 5: Add the pinned start and verification commands**

`start` launches one container with `--gpus all`, `--ipc=host`, the Hugging Face
cache mounted at `/root/.cache/huggingface`, and port mapping
`127.0.0.1:${PORT}:30000`. The SGLang server arguments include:

```text
--model-path RadixArk/Qwen3.8-27B-NVFP4
--revision 319f741cce68d7914884900c138a1fbb70a42f30
--served-model-name qwen3.8-27b-dflash2
--trust-remote-code
--context-length 262144
--mem-fraction-static 0.80
--attention-backend flashinfer
--chunked-prefill-size 8192
--kv-cache-dtype bf16
--reasoning-parser qwen3
--tool-call-parser qwen3_coder
--speculative-algorithm DFLASH
--speculative-draft-model-path maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal
--speculative-draft-model-revision bd7a934213c47a9e7ef69eef36bb3325f47fd1f1
--speculative-draft-model-quantization modelopt_fp4
--speculative-num-draft-tokens 8
--max-running-requests 4
--disable-prefill-cuda-graph
```

Before declaring success, poll `/health`, check `/v1/models`, and require both
`speculative_algorithm='DFLASH'` and `Initialized DFLASH draft runner` in the
container log. `stop` calls `docker rm -f` only after matching the dedicated
container label `com.michele.benchmark=qwen38-dflash2`. `test` invokes Task 2's
client with three repetitions and 512 output tokens by default.

- [ ] **Step 6: Re-run all non-GPU tests**

Run: `python3 -m unittest -v test_run_dflash2.py test_dflash_bench.py test_bench.py`

Expected: all tests PASS and `bash -n run-dflash2.sh` exits 0.

- [ ] **Step 7: Commit the lifecycle wrapper**

```bash
git add .gitignore run-dflash2.sh test_run_dflash2.py
git -c user.name=Codex -c user.email=codex@local commit -m "feat: launch pinned Qwen DFlash2 stack"
```

---

### Task 4: Operator documentation

**Files:**
- Modify: `README.md`

**Interfaces:**
- Documents: prerequisites, storage, lifecycle commands, overrides, artifacts,
  safety boundaries, expected first-start duration, and metric interpretation.

- [ ] **Step 1: Write a failing documentation test**

Add a test that loads `README.md` and asserts it contains all five lifecycle
commands, the exact pinned target and draft names, the DFlash log markers, the
60 tok/s qualification target, and a warning that code quality matters in
addition to throughput.

- [ ] **Step 2: Run the documentation test and verify RED**

Run: `python3 -m unittest -v test_run_dflash2.DocumentationTests`

Expected: FAIL because the DFlash2 section is absent.

- [ ] **Step 3: Add the DFlash2 section to the existing README**

Document this exact first run:

```bash
cd ~/benchmark-qwen
./run-dflash2.sh start
./run-dflash2.sh test
./run-dflash2.sh status
./run-dflash2.sh stop
```

Explain that the initial pull/download may consume roughly 40–65 GB, results
go to `results-dflash2/<timestamp>/`, the server remains resident after `test`,
and `MEM_FRACTION=0.90` is only a deliberate follow-up experiment after 0.80 is
stable. Compare against the existing local vLLM observations: FP8+MTP 18.67
tok/s and NVFP4+MTP 16.72 tok/s.

- [ ] **Step 4: Run all non-GPU tests and verify GREEN**

Run: `python3 -m unittest -v test_run_dflash2.py test_dflash_bench.py test_bench.py`

Expected: all tests PASS.

- [ ] **Step 5: Commit documentation**

```bash
git add README.md test_run_dflash2.py
git -c user.name=Codex -c user.email=codex@local commit -m "docs: document DFlash2 qualification run"
```

---

### Task 5: Run the real DGX Spark qualification

**Files:**
- Create at runtime: `results-dflash2/<timestamp>/config.json`
- Create at runtime: `results-dflash2/<timestamp>/run-01.json`
- Create at runtime: `results-dflash2/<timestamp>/run-02.json`
- Create at runtime: `results-dflash2/<timestamp>/run-03.json`
- Create at runtime: `results-dflash2/<timestamp>/summary.json`
- Create: `DFLASH_RESULTS.md`

**Interfaces:**
- Consumes: `run-dflash2.sh` and the local Docker/NVIDIA runtime.
- Produces: a repeatable qualification result and a concise checked-in report.

- [ ] **Step 1: Verify the host before mutation**

Run:

```bash
df -h /home/michele
docker info --format '{{.ServerVersion}}'
docker run --rm --gpus all ubuntu:24.04 nvidia-smi
./run-dflash2.sh status
```

Expected: at least 70 GB free, Docker reachable, one GB10 visible, and no
conflicting dedicated container.

- [ ] **Step 2: Start the pinned deployment**

Run: `./run-dflash2.sh start`

Expected: image and checkpoints download if absent; health, model listing, and
both DFlash log checks pass. If startup fails, preserve logs and apply the
systematic-debugging workflow before changing any flag.

- [ ] **Step 3: Execute the qualification benchmark**

Run: `./run-dflash2.sh test`

Expected: the quality gate passes and three 512-token code generations produce
positive server-reported token counts. The aspirational median is at least
60 tok/s.

- [ ] **Step 4: Inspect evidence and runtime metrics**

Run:

```bash
./run-dflash2.sh status
docker stats --no-stream qwen38-dflash2-benchmark
python3 -c 'import json; from pathlib import Path; p=max((x for x in Path("results-dflash2").iterdir() if x.is_dir()), key=lambda x: x.stat().st_mtime); print(json.dumps(json.loads((p / "summary.json").read_text()), indent=2))'
```

Record the actual results directory path rather than using the illustrative
angle-bracket path literally.

- [ ] **Step 5: If stable but below target, run one controlled follow-up**

Stop only the dedicated container, restart with `MEM_FRACTION=0.90`, and repeat
the same benchmark. Do this only when the 0.80 run is valid and host memory is
healthy. Do not change target, draft, prompt, output length, or draft-token
budget in the same comparison.

- [ ] **Step 6: Write and commit the measured report**

`DFLASH_RESULTS.md` records date, hardware, immutable image/model pins, effective
flags, quality outcome, per-run tok/s, median, DFlash markers, comparison with
the vLLM baseline, whether 60 tok/s was reached, and the retained results path.

```bash
git add DFLASH_RESULTS.md
git -c user.name=Codex -c user.email=codex@local commit -m "docs: record DGX Spark DFlash2 benchmark"
```

---

## Final Verification

- [ ] Run `python3 -m unittest -v test_run_dflash2.py test_dflash_bench.py test_bench.py`.
- [ ] Run `bash -n run-dflash2.sh`.
- [ ] Run `./run-dflash2.sh status` and confirm the serving configuration and DFlash markers.
- [ ] Inspect `git status --short`; only intentionally ignored runtime artifacts may remain untracked.
- [ ] Compare `DFLASH_RESULTS.md` against the raw `summary.json` before claiming a measured speed.
