# LLM Benchmarking & Optimization Registry Suite

A comprehensive benchmarking pipeline, 5-dimension local LLM evaluation suite, agentic harness runner, and Streamlit dashboard designed to evaluate, optimize, and visualize local LLM serving deployments (`llama.cpp`, `strata`, `basalt`, and LiteLLM routing stacks).

## Directory Structure

- `dashboard.py` - Main interactive Streamlit UI dashboard for browsing historical run data, multi-GPU evaluation, and quantization optimization.
- `benchmark_ui.py` - Simple runner Streamlit UI for direct benchmark execution and real-time streaming output.
- `build_eval_fixtures.py` - Deterministic, zero-PII fixture generator producing the 6-page FR+JA legal OCR gold suite (`ocr_gold/`) and 3-bin multi-needle MRCR tasks (`mrcr_tasks.json`).
- `eval_candidate.py` - Unified 5-dimension local LLM candidate evaluator (speed/prefix-cache/parallel slots, Hermes tool-calling + 4 pytest-verified coding tasks, FR+JA Vision OCR, 3-bin MRCR long-context recall, and Home Assistant Assist).
- `homelab_harness_bench.py` - Curated homelab agentic coding benchmark runner comparing `pi`, `hermes`, `opencode`, and `freehand` on hidden-test golden tasks with isolated workspaces and environments.
- `bench_throughput.py`, `bench_api_hermes.py`, `bench_mrcr.py`, `bench_ocr.py`, `bench_kld_adapters.py`, `deployment_tuple.py` - Modular v0.2 benchmark harnesses and scorers.
- `run_suite.py` - Unified run orchestrator for executing throughput, reasoning, agentic, and KLD benchmark modes.
- `run_matrix.py` - Automated benchmark matrix generator sweeping across models, threads, and quantization settings.
- `agentic_benchmarks.py` - Native Harbor / Terminal-Bench 2.0 wrapper and autonomous multi-turn agent evaluation harness.
- `advanced_benchmarks.py` - Long-context (Needle, RULER, LongBench) and codebase debugging (SWE-bench) benchmark pipeline.
- `kld_benchmark.py` - KV cache quantization Kullback-Leibler (KL) Divergence and perplexity evaluation.
- `populate_history.py` - Utility script to populate the history registry with synthetic benchmark run logs.
- `utils.py` - Centralized security, URL/SSRF validation, credential redaction, and input sanitization helpers.
- `deploy/` - Production deployment specifications, including systemd Quadlet container definitions (`benchmark-ui.container`).
- `history/` - Registry directory storing historical run JSON logs.
- `benchmark.sh` - Bash throughput benchmark script evaluating cold start, KV cache hit, tool calls, and document decode speed.
- `run-tb-pi.sh` - Execution script for Terminal-Bench 2.0 with the `pi` agent and a local inference endpoint.
- `run_ui.sh` - Convenience launcher script for the Streamlit dashboard.
- `requirements.txt` - Python package dependencies (`streamlit`, `pandas`, `plotly`, `requests`, `pillow`).
- `requirements-dev.txt` - Development and test suite dependencies (`pytest`, `pytest-cov`, `pytest-mock`, `pytest-asyncio`, `pytest-xdist`).

## Installation

1. Ensure you have Python 3.14+ installed (CI targets Python 3.15 with `uv`).
2. Install the required Python dependencies:

```bash
pip install -r requirements.txt
# For development and testing tooling:
pip install -r requirements-dev.txt
```

## Quick Start

### 1. Launch the Dashboards

Use the convenience script to launch the main Streamlit dashboard:

```bash
./run_ui.sh
```

Or run either UI dashboard manually:

- **Main Interactive Dashboard (`dashboard.py`)**:
  ```bash
  streamlit run dashboard.py
  ```

- **Simple Runner UI (`benchmark_ui.py`)**:
  ```bash
  streamlit run benchmark_ui.py
  ```

### 2. Run the 5-Dimension Local LLM Evaluation Suite (`build_eval_fixtures.py` & `eval_candidate.py`)

Generate deterministic, zero-PII OCR and MRCR fixtures into a target directory (or let `eval_candidate.py` auto-build them on first run):

```bash
python3 build_eval_fixtures.py --output-dir eval_fixtures
```

Run all 5 evaluation dimensions against any OpenAI-compatible local LLM endpoint:

```bash
python3 eval_candidate.py \
  --label my-candidate \
  --endpoint http://127.0.0.1:8087 \
  --model local-llm \
  --profile glimmer \
  --fixtures-dir eval_fixtures \
  --max-parallel 4 \
  --contexts 4096,16384,65536 \
  --output benchmark_results/my-candidate.json
```

#### Key `eval_candidate.py` Options:
- `--profile {qwen,glimmer,nemochonk}`: Selects model-family official sampling profiles (`think`, `fast`, `ocr`). `glimmer` and `nemochonk` use `reasoning_effort: "low"` in `fast` mode so stock `llama.cpp` and `basalt` do not fall back to high-effort thinking.
- `--fixtures-dir`: Directory containing `ocr_gold/` and `mrcr_tasks.json` (auto-generated when missing).
- `--skip-vision` / `--skip-mrcr`: Skip OCR or MRCR dimensions for text-only or short-context runs.
- `--resume`: Resume an interrupted run from an existing `--output` JSON file.
- `--api-key`: Optional Bearer token (also falls back to `API_KEY` or `OPENAI_API_KEY`).

#### Evaluated Dimensions:
1. **Speed, Prefix Cache & Parallel Slots**: Context prefill/decode curves, ~8K cold/warm prefix-cache speedup, and concurrent slot scaling (`C=1,2,4[,8]`).
2. **Hermes Tool Calling & Executable Coding**: 5 multi-turn tool-calling/recovery checks plus 4 self-contained Python coding tasks (`max_tokens=8192`) graded via `pytest` in ephemeral temp directories.
3. **FR+JA Legal Vision OCR**: 6-page synthetic gold suite scored with `bench_ocr.score_ocr_page` (CER, WER, JSON validity, runaway guard).
4. **Long-Context MRCR Recall**: 3 multi-needle tasks (`32K`, `100K`, `180K`) scored with `bench_mrcr.score_mrcr_task`.
5. **Home Assistant Assist**: 5 bilingual smart-home commands measuring fast-mode TTFT and tool-argument accuracy.

### 3. Run the Homelab Agentic Harness Benchmark (`homelab_harness_bench.py`)

Compare coding harnesses (`pi`, `hermes`, `opencode`, `freehand`) across deterministic multi-file tasks graded against hidden `pytest` verifiers:

```bash
python3 homelab_harness_bench.py \
  --harnesses pi,hermes,freehand \
  --tasks all \
  --model local-llm \
  --repeats 3 \
  --output-dir benchmark_results/homelab_harness
```

#### Harness Isolation & Security Hygiene:
- **Hermes (`hermes`)**: Each run executes inside an ephemeral isolated `HERMES_HOME` temporary directory seeded with read-only (`0400`) copies of minimal config/auth files (`config.yaml`, `.env`, `auth.json`), symlinks to preinstalled runtime directories (`tools`, `bin`, `installs`), and `HERMES_DISABLE_LAZY_INSTALLS=1`. Benchmarking never touches live `~/.hermes/state.db` or triggers `dependency-sync`.
- **FreeHand (`freehand`) & Goose**: On SELinux-enforcing hosts, run third-party agent harnesses such as `FreeHand` or `Goose` inside rootless confined containers (`container_t`, explicit workspace bind mounts, central CA bundle `:ro,z`) or expose a container wrapper via `FREEHAND_BIN`. The `freehand` adapter runs with a scrubbed ephemeral `HOME` and passes `--api-key-env FREEHAND_API_KEY` (compatible with FreeHand v0.1.6+).

### 4. Execute the Unified Suite Runner (`run_suite.py`)

To run throughput, reasoning, agentic, and local KLD quantization analysis under a single command:

```bash
python3 run_suite.py --mode all --endpoint http://127.0.0.1:8083 --model local-llm
```

#### Run Modes:
- `--mode throughput`: Runs the ORM and Markdown throughput workloads via `benchmark.sh`.
- `--mode reasoning`: Runs long-context synthetic and real-world reasoning tasks.
- `--mode agentic`: Runs multi-turn autonomous coding and terminal agent benchmarks (Harbor / Terminal-Bench 2.0 or standalone harness).
- `--mode kld`: Compiles the native `llama-perplexity` binary and runs KLD analysis locally.
- `--mode all`: Orchestrates all of the above sequentially.

#### CLI Arguments:
- `--endpoint`: Server endpoint URL (default: `http://127.0.0.1:8083`).
- `--model`: Model alias or name loaded on the endpoint.
- `--tokens`: Target token context length or standard tier (e.g. `8k`, `32k`, `64k`, `128k`, `240k`, or integer).
- `--max-tokens`: Maximum output and reasoning tokens to generate (default: `16384`).
- `--agentic-tasks`: Task filter for agentic benchmark suite (e.g. `all`, `fix-syntax`, `log-analysis`, `git-repair`, `env-config`).
- `--api-key`: API key for Bearer authentication (falls back to `API_KEY` / `OPENAI_API_KEY` environment variables).
- `--gguf-path`: Local GGUF file path (for KLD mode, auto-detects Hugging Face cache if blank).
- `--corpus`: Corpus prose file path for local perplexity calculation.

---

## Automated Testing & CI/CD

Install development dependencies and run lint + unit tests with the 100% branch-coverage gate:

```bash
pip install -r requirements-dev.txt ruff
ruff check .
COVERAGE_CORE=sysmon pytest -n auto --dist worksteal \
  --cov=deployment_tuple --cov=bench_throughput --cov=bench_api_hermes \
  --cov=bench_mrcr --cov=bench_ocr --cov=bench_kld_adapters \
  --cov=build_eval_fixtures --cov=eval_candidate --cov=run_suite \
  --cov=agentic_benchmarks --cov=homelab_harness_bench --cov=utils \
  --cov=populate_history --cov-fail-under=100 --cov-report=term-missing
```

Continuous integration and dependency maintenance are automated via GitHub Actions:
- **CI Pipeline (`.github/workflows/ci.yml`)**: Runs path-filtered `classify`, Python 3.15 + `uv` dependency installation, `ruff check .`, parallel `pytest` (`pytest-xdist` + `COVERAGE_CORE=sysmon`) enforcing `--cov-fail-under=100` (with `branch = true`), and final `ci-gate` verification.
- **Dependabot Automation (`.github/workflows/dependabot.yml`)**: Automated review, auto-approval, and auto-merge for non-breaking (minor/patch) dependency updates.

---

## Historical Run Registry Schema

All `run_suite.py` executions export structured JSON logs saved under `history/run_[timestamp].json`:

```json
{
    "run_metadata": {
        "timestamp": "2026-12-19T19:33:00.000000",
        "target_endpoint": "http://127.0.0.1:8087",
        "cli_arguments": ["--mode", "throughput", "--model", "local-llm"]
    },
    "model_settings": {
        "model_name": "local-llm",
        "base_quantization": "Q4_K_XL",
        "kv_cache_quant": "q8_0",
        "threads": 16,
        "ubatch_size": 512,
        "batch_size": 2048,
        "flash_attn": "true",
        "n_gpu_layers": 99
    },
    "throughput_metrics": {
        "prefill_speed": 1326.0,
        "decode_speed": 42.04,
        "ttft": 3.43
    },
    "reasoning_accuracy": {
        "needle": "Pass",
        "ruler": "Pass",
        "longbench": "Pass",
        "swe_bench": "Pass"
    },
    "quantization_loss": {
        "perplexity": 3.9682,
        "mean_kld": 0.00115,
        "same_top_match_percent": 98.1
    }
}
```

---

## Production Deployment & Persistence

The Benchmark UI is deployed in production as a rootless Podman Quadlet container managed by `systemd`.

### Persistence Architecture

Benchmark run outputs are written to `/app/history` inside the container (`dashboard.py`, `run_suite.py`, etc.). To prevent benchmark run history from being clobbered across container image updates (`AutoUpdate=registry`) or Quadlet service restarts, the container definition mounts a dedicated host directory with SELinux private relabeling (`:Z`):

```text
Host Path:      /mnt/DATA/boy/prod/benchmark-ui/data/history
Container Path: /app/history
SELinux Mode:   :Z
```

### Installation

1. Ensure the host persistence directory exists (or seed it from existing runs):
   ```bash
   mkdir -p /mnt/DATA/boy/prod/benchmark-ui/data/history
   cp -n history/run_*.json /mnt/DATA/boy/prod/benchmark-ui/data/history/
   ```

2. Copy the vendored Quadlet unit into the user's systemd Quadlet directory:
   ```bash
   cp deploy/benchmark-ui.container ~/.config/containers/systemd/
   ```

3. Reload systemd and restart the service:
   ```bash
   systemctl --user daemon-reload
   systemctl --user restart benchmark-ui
   ```

### Backup Recommendations

Because benchmark runs are persisted to `/mnt/DATA/boy/prod/benchmark-ui/data/history`, backups can be taken directly from the host filesystem without stopping the container:

```bash
tar -czvf benchmark-history-$(date +%Y%m%d_%H%M%S).tar.gz -C /mnt/DATA/boy/prod/benchmark-ui/data history
```
