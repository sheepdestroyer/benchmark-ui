# Homelab LLM Benchmark UI (`v2.0.0`)

Interactive 4-tab Streamlit analytics dashboard and reproducible local LLM, coding harness, and Switchyard routing evaluation suite for `x570.vendeuvre.lan` and `gx10.vendeuvre.lan`.

## Architecture

```
dashboard.py (~60L thin shell)
├── ui/                         # 4 Streamlit tabs + dark telemetry styles
│   ├── styles.py
│   ├── tab_models.py           # Tab 1: Local Model & Engine Matrix + Spillover Sweep
│   ├── tab_harnesses.py        # Tab 2: Harness Lab (Pi / Hermes / Goose / FreeHand / OpenCode)
│   ├── tab_routing.py          # Tab 3: LLM-Routing, Switchyard, Langfuse/Raven & AA v5.1 Pareto Lab
│   └── tab_runner_history.py   # Tab 4: In-Container Eval Runner, CLI Recipes, Dropzone & Legacy Archive
├── core/                       # Zero-Streamlit domain/analytics layer (100% branch coverage)
│   ├── schemas.py              # eval-candidate-v2, harness-bench-v2, routing-snapshot-v2, legacy run_*.json
│   ├── gates.py                # Hard promotion gates (OCR, HASS, C=8, MRCR, Coding + Tools)
│   ├── storage.py              # Scans /app/history + /app/snapshots:ro,z + atomic validated import
│   ├── endpoints.py            # SSRF-guarded endpoints.json (0600) CRUD + /v1/models probe
│   ├── runner.py               # Safe eval_candidate.py launcher + host CLI recipe generator
│   ├── routing_client.py       # Fail-open LAN LLM-Routing & read-only Langfuse API clients
│   ├── routing_analytics.py    # AA v5.1 convex hull, Option 2B curve, ssim cutoff simulator, SpendLogs, Raven
│   └── charts.py               # Dark-theme Plotly figure builders
├── eval_candidate.py           # Unified 5-dimension local LLM evaluator (eval-candidate-v2)
├── build_eval_fixtures.py      # Deterministic zero-PII FR+JA OCR & 32K/100K/180K MRCR fixtures
├── homelab_harness_bench.py    # Multi-file agentic coding benchmark (Pi, Hermes, Goose, FreeHand, OpenCode)
├── spillover_bench.py          # StickyQfnRouter spillover threshold x concurrency sweep
├── bench_ocr.py / bench_mrcr.py / deployment_tuple.py / utils.py
└── scripts/sync_routing_snapshot.py  # Host exporter for SpendLogs, AAII Pareto & Langfuse snapshots
```

## Quick CLI Recipes

```bash
# 1. Build deterministic zero-PII OCR + MRCR fixtures
python3 build_eval_fixtures.py --output-dir eval_fixtures

# 2. Run 5-dimension evaluation against x570-llm or gx10-llm
python3 eval_candidate.py \
  --label x570-glimmer15 \
  --endpoint https://x570-llm.vendeuvre.lan \
  --model x570-llm \
  --profile glimmer \
  --max-parallel 8 \
  --contexts 4096,16384,65536 \
  --save-to-history /mnt/DATA/boy/prod/benchmark-ui/data/history \
  --output benchmark_results/x570-glimmer15.json

# 3. Run multi-harness coding benchmark (Pi, Hermes, FreeHand, Goose, OpenCode)
python3 homelab_harness_bench.py \
  --tasks all --harnesses pi,hermes,freehand,goose \
  --model local-llm --repeats 3

# 4. Run StickyQfnRouter spillover sweep (thresholds x concurrencies)
python3 spillover_bench.py \
  --endpoint https://llm-routing.vendeuvre.lan \
  --model local-llm \
  --thresholds 1,2,3,4,8 --concurrencies 1,2,4,6,8 \
  --output /mnt/DATA/boy/prod/benchmark-ui/data/snapshots/routing/spillover_latest.json

# 5. Export SpendLogs, AA v5.1 Pareto & Langfuse snapshots (SELinux container_file_t)
python3 scripts/sync_routing_snapshot.py \
  --snapshots-dir /mnt/DATA/boy/prod/benchmark-ui/data/snapshots
```

## Production Quadlet Deployment (`deploy/benchmark-ui.container`)

- **Image**: `ghcr.io/sheepdestroyer/benchmark-ui:latest` (`python:3.15-slim` + `uv --compile-bytecode`, `fonts-dejavu-core`, `fonts-ipafont-gothic`, `pytest`)
- **Storage**:
  - `/mnt/DATA/boy/prod/benchmark-ui/data/history:/app/history:Z` — container writes (`evals/`, `endpoints.json` `0600`, drag-and-drop imports, read-only legacy `run_*.json` archive)
  - `/mnt/DATA/boy/prod/benchmark-ui/data/snapshots:/app/snapshots:ro,z` — host CLI snapshot exports (`evals/`, `harness/`, `routing/`)
- **Read-Only Telemetry Env**: `EnvironmentFile=/mnt/DATA/boy/prod/benchmark-ui/langfuse-read.env` (`LANGFUSE_HOST`, `LANGFUSE_READ_PUBLIC_KEY`, `LANGFUSE_READ_SECRET_KEY`, `LLM_ROUTING_URL`). Quadlet `[Container] EnvironmentFile=` requires this `0600` file to exist; it may be empty if Langfuse read telemetry is unused.
- **Daily Snapshot Sync Timer**: `benchmark-ui-snapshot-sync.timer` (`06:30` daily, `OnFailure=unit-failure-mail@%n.service`) runs `scripts/sync_routing_snapshot.py --snapshots-dir /mnt/DATA/boy/prod/benchmark-ui/data/snapshots` and enforces `chcon -R -t container_file_t` (`SEL4`) so the confined container can read `/app/snapshots:ro,z`.
- **Ingress**: `127.0.0.1:8501` behind HAProxy (`https://benchmark.vendeuvre.lan`), central CA bundle `:ro,z`, and `log-priority-splitter.sh:ro,z`.

## Local Development & CI Quality Gates

CI enforces `ruff check`, `ruff format --check`, `mypy`, and **109 tests @ 100% branch coverage** (`4a04c76`, Python `3.15`) across all non-UI modules:

```bash
uv venv .venv && uv pip install --python .venv/bin/python --compile-bytecode -r requirements.txt -r requirements-dev.txt
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy dashboard.py ui core scripts/sync_routing_snapshot.py eval_candidate.py build_eval_fixtures.py homelab_harness_bench.py spillover_bench.py bench_ocr.py bench_mrcr.py deployment_tuple.py utils.py
COVERAGE_CORE=sysmon .venv/bin/pytest -n auto --dist worksteal \
  --cov=core --cov=scripts.sync_routing_snapshot --cov=eval_candidate \
  --cov=build_eval_fixtures --cov=homelab_harness_bench --cov=spillover_bench \
  --cov=bench_ocr --cov=bench_mrcr --cov=deployment_tuple --cov=utils \
  --cov-branch --cov-fail-under=100 --cov-report=term-missing
```
