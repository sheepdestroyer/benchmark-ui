# Changelog

All notable changes to the LLM Benchmarking and Server Router project are documented below.

## [Unreleased]

## [v2.0.0] - 2026-12-22 - Full Benchmark UI v2 Refactor (4-Tab Lab, `core/` Analytics, Goose & Spillover Sweep)

### Added
*   **4-Tab Modular Streamlit UI (`dashboard.py`, `ui/`)**: Replaced the monolithic 2,100-line `dashboard.py` with a thin ~70-line entrypoint backed by `ui/{styles,tab_models,tab_harnesses,tab_routing,tab_runner_history}.py`:
    1. *Local Model & Engine Matrix*: Live `x570`/`gx10` pool status banner, hard Promotion Gate Scorecard (`llm-stack-evaluation.md` §1), Prefill/Decode + Prefix-Cache speedup, `C=1..8` concurrency + Spillover Sweep curves, FR+JA OCR CER heatmap, MRCR recall matrix, Tools/Coding/HASS table, and Candidate A/B delta.
    2. *Harness Lab*: `Pi` / `Hermes` / `Goose` / `FreeHand` / `OpenCode` "Crutch vs. Cage" crossover charts, cache-reuse vs cost scatter, and per-task failure inspector.
    3. *LLM-Routing & Switchyard Efficiency Lab*: Live Switchyard & pool telemetry, Langfuse scorecard + Raven-1/Hindsight rubrics, Option 2B cache-penalty curve, interactive `ssim` Turn-0 cutoff slider (`0.50–0.95`), AA v5.1 real-cost upper convex hull, and `LiteLLM_SpendLogs` zero-leak audit.
    4. *Run & Compare / History*: In-container `eval_candidate.py` runner with canonical `https://*.vendeuvre.lan` defaults, live streaming output, cancel button, host CLI recipe generator, validated drag-and-drop JSON dropzone, CSV/JSON registry export, and collapsible read-only Legacy Archive (`run_*.json`).
*   **Zero-Streamlit `core/` Domain & Analytics Package**: Added `core/{schemas,gates,storage,endpoints,runner,routing_client,routing_analytics,charts}.py` at **100.00% statement and branch coverage** with `mypy` strictness.
*   **Goose Harness Adapter & Spillover Benchmark (`homelab_harness_bench.py`, `spillover_bench.py`)**: Added `goose` CLI adapter (`GOOSE_BIN`) + `harness-bench-v2` schema, plus `spillover_bench.py` (`routing-snapshot-v2`, `kind: "spillover_sweep"`) for StickyQfnRouter threshold efficiency sweeps.
*   **Host Snapshot Exporter (`scripts/sync_routing_snapshot.py`)**: Exports PostgreSQL `LiteLLM_SpendLogs`, AA v5.1 `aaii_paid_scores.json`, read-only Langfuse scorecards, and optional artifacts into `/app/snapshots:ro,z` with `chcon -R -t container_file_t` (`SEL4`).

### Changed
*   **Containerfile & Quadlet (`Containerfile`, `deploy/benchmark-ui.container`)**: Migrated image install to `uv --compile-bytecode`, added `fonts-dejavu-core` + `fonts-ipafont-gothic` + `pytest`, dropped `jq`, mounted `/app/snapshots:ro,z`, and wired `EnvironmentFile=/mnt/DATA/boy/prod/benchmark-ui/langfuse-read.env` using a required absolute path (`0600`, may be empty if Langfuse read telemetry is unused; fixed invalid `EnvironmentFile=-/...` syntax in PR #187, `45d9061`).
*   **Strict CI Gates (`.github/workflows/ci.yml`, `pyproject.toml`)**: Removed all `ruff format` exclusions, moved tests to `tests/`, folded `pytest.ini` into `pyproject.toml`, and enforced `ruff check`, `ruff format --check`, `mypy`, and **109 tests @ 100.00% branch coverage** across all 18 non-UI modules.

### Fixed
*   **Spillover Sweep Per-Worker Session Isolation (`spillover_bench.py`)**: Passed a unique `x-session-id` per concurrent worker so concurrent sweep requests do not collide on StickyQfnRouter session pins (PR #188, `4a04c76`).

### Removed
*   **Legacy Cruft Purge (~18,700 LOC)**: Removed obsolete v0/v1 modules (`benchmark_ui.py`, `run_suite.py`, `bench_throughput.py`, `bench_api_hermes.py`, `bench_kld_adapters.py`, `advanced_benchmarks.py`, `agentic_benchmarks.py`, `kld_benchmark.py`, `run_matrix.py`, `populate_history.py`, shell wrappers, `toy_repo/`, `TODO.md`, 28 git-tracked fake `history/run_2026-09-15T*.json` files, and 11 obsolete test files).

## [v0.1.7] — Pre-v2 Historical Archive

### Added
*   **Native Harbor & Standalone Agentic Benchmark Harness (`agentic_benchmarks.py`, `run_suite.py`)**: Implemented full agentic evaluation harness supporting official Harbor CLI (`harbor run`) over rootless Podman socket (`unix:///run/user/$UID/podman/podman.sock`) and an autonomous 4-task multi-turn sandbox runner (`fix-syntax`, `log-analysis`, `git-repair`, `env-config`) with process-group kill isolation (`os.killpg`), sanitized environments, and `--mode agentic` CLI orchestration (PR #153 / Issue #149).
*   **Scalable Context Tiers & Dynamic Timeout Scaling (`utils.py`, `advanced_benchmarks.py`, `dashboard.py`)**: Centralized standard context tier presets (`8k`, `32k`, `64k`, `128k`, `240k`) with input parser `parse_context_tokens`, added dynamic timeout calculation bounded to $[300, 7200]$s in `call_endpoint`, added `--max-tokens` CLI support across runners, and added synchronized tier selector in the Streamlit runner UI (PR #152 / Issue #148).
*   **Agentic Telemetry, Visualizations & History Schema (`dashboard.py`)**: Ingested `agentic_metrics` and `token_breakdown` in `_parse_run_file`, added summary cards (`Agentic Suite`, `Agentic Pass Rate`, `Agentic Turns`, `Tool Calls`), side-by-side comparison tables formatted cleanly with `pd.notna` to eliminate `"nan"` strings, Plotly Context Scaling curves (up to 240k tokens), and Reasoning Token Ratio charts (PR #154 / Issue #150).
*   **Decoupled Buggy SWE-bench Fixture (`toy_repo/fixtures/buggy_calculator.py`, `advanced_benchmarks.py`)**: Decoupled the order-of-operations bug from the clean test repository into `toy_repo/fixtures/buggy_calculator.py`, ignored in `pytest.ini`, with atomic backup/restoration via `os.replace` and configurable output token limits (default `max_tokens=16384`) to prevent reasoning token starvation (PR #151 / Issue #147).
*   **Clean Historical Baseline Reset & Live Multi-Mode Telemetry (`history/`, `populate_history.py`)**: Archived legacy runs into `history/archive_legacy/` (gitignored), seeded 24 baseline runs with `populate_history.py`, validated live reasoning benchmarks with SWE-bench passing 100%, standalone agentic suite passing 3/3 tasks, deep context scaling at 32k tokens, and verified Langfuse session tracking on `https://llm-routing.vendeuvre.lan` (PR #155).

## [v0.1.6] - 2026-09-14 - Dynamic Model Retrieval, SSRF LAN Allowlist & Persistent Endpoint Management

### Added
*   **Persistent Endpoint Management Form (`dashboard.py`)**: Added interactive endpoint management in the benchmark runner tab supporting CRUD operations for saved endpoints stored at `history/endpoints.json` with restrictive `0o600` permissions, atomic writes, and sensible defaults (`Local Llama Router` on `http://127.0.0.1:8083` and `Production LLM-Routing` on `https://llm-routing.vendeuvre.lan`) (PR #143 / Issue #141).
*   **Dynamic Model Retrieval from Inference Endpoints (`dashboard.py`)**: Added `fetch_available_models` querying `/v1/models` dynamically from active endpoints with Bearer token authentication support, on-demand refresh button, and graceful fallback with custom model text entry (PR #142 / Issue #140).
*   **API Key & Bearer Token Authentication Threading (`run_suite.py`, `advanced_benchmarks.py`, `benchmark.sh`)**: Added `--api-key` parameter and `API_KEY` / `OPENAI_API_KEY` environment variable fallbacks across all benchmark runners and scripts, attaching `Authorization: Bearer <key>` headers to model queries, completions, and throughput shell benchmarks (PR #143 / Issue #141).
*   **Comprehensive Test Coverage Expansion (`test_dashboard.py`, `test_run_suite.py`, `test_advanced_benchmarks.py`, `test_utils.py`)**: Added 57 new unit tests expanding the test suite to **403 passing tests** (100% pass rate), verifying dynamic model fetching, SSRF private ranges, JSON persistence, CLI argument redaction, and subprocess environment injection (PR #142, PR #143).

### Security & Hardening
*   **Configurable SSRF LAN & Private IP Allowlist (`utils.py`)**: Enhanced `validate_endpoint_url` with `allow_private: bool = False` (defaulting to False for backwards compatibility). When `allow_private=True`, LAN and private subnets (`192.168.0.0/16`, `10.0.0.0/8`, `172.16.0.0/12`, `127.0.0.0/8`, `::1`, `fc00::/7`) are safely permitted for local benchmark execution while strictly rejecting cloud metadata endpoints (`169.254.169.254`), link-local IPv4/IPv6, multicast, and reserved addresses (PR #142 / Issue #140).
*   **Credential Masking & Redaction (`utils.py`, `dashboard.py`, `run_suite.py`, `advanced_benchmarks.py`)**: Added `redact_cli_args` helper to redact API keys (`********`) from both the user-facing Streamlit runner banner and git-tracked historical benchmark logs (`history/run_*.json`) (PR #143 / Issue #141).
*   **Endpoint URL Normalization & Restrictive Permissions**: Stripped trailing slashes (`.rstrip("/")`) on all saved endpoints to prevent malformed double-slash routing errors, and enforced `0o600` permissions on `history/endpoints.json` (PR #143 / Issue #141).
*   **Streamlit Widget Dynamic State Synchronization (`dashboard.py`)**: Resolved Streamlit widget retention bug by generating dynamic keys tied to the selected endpoint (`selected_manage` / `selected_endpoint`), ensuring accurate form field population during add and edit workflows (PR #143 / Issue #141).

### Fixed
*   **Active Server Default Port Alignment (`dashboard.py`, `run_suite.py`, `advanced_benchmarks.py`)**: Updated the default inference server endpoint port from inactive `8081` to the live `llama-router` port `8083` across all dashboard inputs, CLI argument defaults, and documentation (PR #142 / Issue #140).
*   **Eliminated Obsolete Hardcoded Fallback Models (`dashboard.py`)**: Removed obsolete hardcoded fallback model list (`unsloth/Qwen3.6-27B-GGUF:...`) in favor of dynamic endpoint interrogation with informative connection error reporting (PR #142 / Issue #140).

## [v0.1.5] - 2026-09-14 - Performance Optimizations, Presets Prefix Normalization & Complete Test Coverage Expansion

### Added
*   **Unit Tests for `call_endpoint` (`test_advanced_benchmarks.py`)**: Comprehensive test suite covering SSE chunk parsing, delta content/reasoning accumulation, usage metrics, first token detection (TTFT), non-200 HTTP responses, network exceptions, malformed JSON chunks, and non-string payload type safety (PR #135 / Issue #129).
*   **Unit Tests for `get_model_settings_from_endpoint` (`test_advanced_benchmarks.py`)**: Comprehensive test suite testing `/v1/models` querying, CLI flag parsing (`--threads`, `--batch-size`, `--ubatch-size`, cache types), preset block key-value extraction, speculative draft detection, and base quantization resolution (PR #136 / Issue #130).
*   **Unit Tests for `run_swe_test` & `main` CLI Dispatcher (`test_advanced_benchmarks.py`)**: End-to-end tests for SWE-bench workflow (AST safety check, toy repository backup/restoration, unit test subprocess outcomes) and CLI runner parameter matrix (`--benchmark needle|ruler|longbench|swe|all` and custom `--output` JSON files) (PR #138 / Issue #132).
*   **Unit Tests for Visualization & Streamlit Components (`test_dashboard.py`)**: Added `TestBuildThroughputFigure` (empty DataFrames, missing columns, non-DataFrame inputs, multi-model/quant grouping), `TestParseRunFile` (corrupt JSON, missing fields, raw GGUF filename cleaning), and `TestEnqueueOutput` (multi-line stream reading, thread-safe queue buffering, stream closure, and error suppression) (PR #133, PR #137, PR #138).
*   **Defensive Type Validation for `generate_filler_text` (`advanced_benchmarks.py`)**: Enforced explicit numeric type verification (`isinstance(target_tokens, (int, float)) and not isinstance(target_tokens, bool)`) raising `TypeError` on invalid inputs, with corresponding test suite in `test_advanced_benchmarks.py` (PR #137 / Issue #131).

### Optimized
*   **Throughput Plotting DataFrame Grouping (`dashboard.py`)**: Extracted `build_throughput_figure` and replaced nested $O(M \times N)$ boolean filtering and sorting with upfront `.sort_values(by="Context Length")` and `groupby(["Model", "KV Quant"], sort=True)`, delivering a **~4.2x speedup** on dashboard chart generation while eliminating inner-loop hover template and `list(zip(...))` allocations (PR #133 / Issue #127).
*   **SSE Streaming String Concatenation (`advanced_benchmarks.py`)**: Replaced quadratic string concatenation (`+=`) in `call_endpoint` with list chunk accumulation (`response_chunks.append`, `reasoning_chunks.append`) joined via `"".join()`, eliminating memory reallocations during long completions (PR #135 / Issue #129).

### Fixed & Hardened
*   **Model Presets Organization Prefix Normalization (`advanced_benchmarks.py`, `dashboard.py`, `run_matrix.py`)**: Added `_normalize_repo_id` and `_repo_id_matches` to strip leading `unsloth/` prefixes case-insensitively, guaranteeing symmetrical matching against section names, `hf-repo` attributes, and comma-separated aliases (PR #134 / Issue #128).
*   **Presets File Fallback Discovery (`resolve_presets_path`)**: Implemented fallback discovery across `advanced_benchmarks.py`, `dashboard.py`, and `run_matrix.py` to automatically detect `../llama.cpp/model_presets.ini` when `../llama.cpp/profiles/model_presets.ini` is absent, while honoring the `PRESETS_FILE` environment variable (PR #134 / Issue #128).
*   **Runtime Server Settings Preservation (`run_suite.py`)**: Guarded `get_model_settings` so that `presets_meta` from `[*]` global defaults does not clobber dynamically discovered server runtime arguments (`threads`, `batch_size`, `ubatch_size`) (PR #134 / Issue #128).
*   **SSE Chunk Type Safety (`advanced_benchmarks.py`)**: Validated that `content` and `reasoning_content` are string instances inside the chunk processor, logging warnings and skipping non-string payloads rather than raising unhandled `TypeError` during final join (PR #135 / Issue #129).

### Refactored
*   **Modularized Run History Ingestion (`dashboard.py`)**: Extracted `_parse_run_file(filepath)` from `load_runs()`, isolating JSON parsing, profile sanitization, base quantization resolution, and speculative draft fallbacks into a testable standalone unit (PR #138 / Issue #132).
*   **Modularized Model Settings Parser (`advanced_benchmarks.py`)**: Extracted `_parse_endpoint_model_args` and `_parse_endpoint_preset_block` from `get_model_settings_from_endpoint` (PR #136 / Issue #130).
*   **Modularized Subprocess Output Reader (`dashboard.py`)**: Extracted `enqueue_output(out, q)` to module scope with guaranteed resource closure in `finally` (PR #137 / Issue #131).
*   **Modularized Benchmark Runner Helpers (`advanced_benchmarks.py`)**: Extracted `_extract_code_block_from_response`, `_print_benchmark_summary`, and `_save_run_data` (PR #138 / Issue #132).

## [v0.1.4] - 2026-09-12 - Persistent History Quadlet Storage & CI/CD Pipelines

### Added
*   **Persistent Quadlet History Storage (`deploy/benchmark-ui.container`)**: Vendored production Quadlet container specification declaring persistent host bind-mount `Volume=/mnt/DATA/boy/prod/benchmark-ui/data/history:/app/history:Z` to guarantee benchmark runs survive container restarts and automatic image redeployments (PR #126 / Issue #70).
*   **Quadlet Validation & Regression Test Suite (`test_deploy.py`)**: Added comprehensive 19-test suite (100% coverage) asserting volume persistence, private SELinux `:Z` labeling, strict `127.0.0.1` loopback bindings, health check probes, container metadata, and robust INI parsing error paths (PR #126 / Issue #70).
*   **Automated GitHub Actions CI (`.github/workflows/ci.yml`)**: Continuous integration workflow running `pytest` with coverage on pushes and pull requests targeting `master` (PR #125 / Issue #124).
*   **Dependabot Automation Workflow (`.github/workflows/dependabot.yml`)**: Auto-approves and enables auto-merge for non-breaking (minor/patch) Dependabot pull requests using `dependabot/fetch-metadata` (PR #125 / Issue #124).
*   **Dedicated Test Requirements (`requirements-dev.txt`)**: Explicit test and coverage dependencies (`pytest`, `pytest-cov`, `pytest-mock`, `pytest-asyncio`, `pytest-xdist`) (PR #125 / Issue #124).

### Changed
*   **Modernized Dependabot Configuration (`.github/dependabot.yml`)**: Added `docker` package ecosystem for `Containerfile`, semantic commit prefixes (`chore(deps-python)`, `chore(deps-docker)`, `chore(deps-actions)`), dependency grouping for development libraries, and scheduled Monday execution windows (PR #125 / Issue #124).
*   **Ignored Host Data Directories (`.gitignore`)**: Added `data/` to `.gitignore` to prevent host deployment data and local evaluation scratch runs from polluting version control (PR #126 / Issue #70).
*   **Production Deployment Documentation (`README.md`)**: Documented persistent Quadlet deployment architecture, host storage paths, setup steps, and backup recommendations (PR #126 / Issue #70).

## [v0.1.3] - 2026-09-11 - AST Sandbox Security Hardening, Presets Config Caching & Complete UI Test Coverage

### Added
*   **Comprehensive `benchmark_ui.py` Test Suite (`test_benchmark_ui.py`)**: Reached 99% test coverage (250/251 statements covered) on `benchmark_ui.py`, testing `list_models` (API success, empty payloads, HTTP status errors, connection/timeout exceptions, and malformed JSON) and `run_benchmark_stream` (URL/model validation errors, missing script handling, dynamic chmod fallback, real-time stdout streaming, non-zero exit code reporting, and process cleanup) (PR #123 / Issue #110).
*   **Perplexity Binary Compilation Test Suite (`test_kld_benchmark.py`)**: Achieved 100% coverage on `compile_perplexity_binary` in `kld_benchmark.py`, covering existing binary reuse, cmake subprocess invocation, post-build binary presence validation, and clean `SystemExit(1)` error handling with isolated mocks (PR #116 / Issue #113).
*   **AST Sandbox Security Test Suite (`test_advanced_benchmarks.py`)**: Added `TestASTSafetyCheck` (132 subtests) verifying that standard algorithms, math operations, and benign Python idioms pass cleanly while blocking arbitrary code execution exploits, including `__import__`, `globals()`, `vars()`, `operator.attrgetter`, and dunder string constants (PR #120 / Issue #109).
*   **Presets Caching Test Suite (`test_advanced_benchmarks.py` & `test_run_matrix.py`)**: Added `TestPresetsConfigAndAlias` and `TestLoadPresetsSections` asserting cache hits, path fallback, corrupt INI handling, and exact/case-insensitive model alias resolution (PR #117 / Issue #111).

### Security & Hardening
*   **AST Code Execution Sandbox Hardening (`advanced_benchmarks.py`)**: Completely hardened `is_safe_code` against AST evasion techniques:
    *   Blocked all dangerous builtins: `eval`, `exec`, `open`, `compile`, `getattr`, `setattr`, `delattr`, `globals`, `locals`, `vars`, `dir`, `exit`, `quit`.
    *   Blocked dangerous modules: `os`, `sys`, `subprocess`, `shutil`, `socket`, `pty`, `posix`, `ctypes`, `inspect`, `pickle`, `asyncio`, `pathlib`, `io`, `runpy`, `operator`, `tempfile`, etc.
    *   Inspected `ast.Constant` string literals to prevent reflection and dictionary lookups of sensitive dunders (`__builtins__`, `__globals__`, `__subclasses__`, `__code__`, `__import__`).
    *   Whitelisted legitimate benchmark patterns including `re.compile(...)`, class lifecycle dunders (`__init__`, `__str__`, etc.), private attributes (`self.__var`), and `from __future__ import annotations` (PR #120 / Issue #109).
*   **Context Length Tokens Bounds (`dashboard.py`)**: Added `min_value=1` and `max_value=262144` constraints to `st.number_input` and implemented defensive validator `validate_new_tokens` ensuring integer token lengths within safe bounds, preventing OOM crashes (PR #115 / Issue #112).
*   **Restricted GGUF File Path Validation (`dashboard.py`)**: Enforced `.gguf` extension checks and restricted allowed home subdirectories to `~/.cache` and `~/models`, preventing arbitrary file existence probing across the user's home root directory (PR #115 / Issue #112).

### Optimized
*   **LRU Caching for Model Presets**: Implemented `@functools.lru_cache` for `load_presets_config` and `map_repo_to_preset_alias` in `advanced_benchmarks.py` and `load_presets_sections` in `run_matrix.py`, eliminating redundant disk I/O when resolving model aliases or evaluating matrix completion (PR #117 / Issue #111).

## [v0.1.2] - 2026-09-11 - Test Suites, Caching & Validator Hardening

### Added
*   **Unit Tests for `run_matrix.py` (`test_run_matrix.py`)**: 100% coverage suite testing `TeeLogger` I/O buffering, non-zero exit handling in `restart_router_service`, run identifier matching, corrupt run log parsing, and ISO timestamp error logging (PR #100 / Issue #94).
*   **Unit Tests for `run_suite.py` (`test_run_suite.py`)**: 99% coverage suite testing model settings endpoint querying, connection timeout/error fallback handling, malformed argument parsing, quantization priority resolution, and atomic history writing (PR #101 / Issue #95).
*   **Unit Tests for `populate_history.py` (`test_populate_history.py`)**: 98% coverage suite validating synthetic history file generation, schema integrity, and `--force` cleanup safety in isolated temporary directories (PR #97 / Issue #96).
*   **Unit Tests for Validators (`test_dashboard.py`)**: Added `TestDashboardValidators` validating `validate_gguf_path` existence/file checks, symlink resolution, directory traversal protection against allowed parent bounds, and `validate_corpus_name` basename sanitization (PR #98 / Issue #91).
*   **Expanded Security & Exception Testing (`test_utils.py`)**: Achieved 100% test coverage on `utils.py`, testing empty/whitespace URLs, unsupported schemes, port boundary validations, multi-IP DNS resolution blocking for SSRF, and private IPv6/IPv4 address ranges (PR #99 / Issue #92).

### Optimized
*   **Dashboard Run History Caching**: Added `@st.cache_data(ttl=60)` with fallback support to `load_runs` in `dashboard.py`, significantly improving responsiveness during UI reruns and filtering while automatically discovering new runs within 60 seconds (PR #104 / Issue #93).

### Fixed & Hardened
*   **Corpus Name Whitespace Sanitization**: Hardened `validate_corpus_name` in `dashboard.py` to reject whitespace-only strings and strip leading/trailing whitespace from sanitized basenames, preventing downstream `FileNotFoundError` (PR #98).

## [v0.1.1] - 2026-09-10 - Quality Hardening, Test Consolidation & Performance

### Added
*   **Unit Tests for `fmt_num`**: Added comprehensive test cases in `test_dashboard.py` covering formatting of valid floats, integers, negative values, string fallbacks, NaN/Inf, pandas `pd.NA` identity, booleans, and sequences (PR #76 / Issue #81).
*   **Unit Tests for `generate_filler_text`**: Added test suite in `test_advanced_benchmarks.py` validating word count, token estimation, non-emptiness, and repetition behavior (PR #75 / Issue #82).
*   **Unit Tests for `extract_reasoning_acc_data`**: Added edge-case test suite in `test_dashboard.py` asserting graceful degradation on missing required columns, missing test suites, empty DataFrames, and duplicate column names.
*   **Comprehensive `test_utils.py` Suite**: Expanded test coverage for `utils.py` to 97%, validating SSRF protections, loopback allowance, IPv6/IPv4 private subnet filtering, model name validation, corpus name validation, and GGUF path validation.

### Optimized
*   **INI Configuration Parsing Caching**: Implemented `@functools.lru_cache(maxsize=1)` for `_get_presets_config` in `dashboard.py` to cache parsed `model_presets.ini` configurations, eliminating redundant disk I/O across `map_repo_to_preset_alias` and `get_preset_metadata` (PR #74 / Issue #80).
*   **DataFrame Row Iteration**: Replaced high-overhead `.iterrows()` with `.itertuples(index=False, name=None)` in `dashboard.py` for chart data extraction, significantly improving chart rendering performance for large historical benchmark sets (PR #73 / Issue #78).

### Fixed & Hardened
*   **`fmt_num` Robustness**: Hardened `fmt_num` against array ambiguity exceptions (`ValueError: The truth value of an array with more than one element is ambiguous`), `pd.NA` equality evaluation errors, and handled NaN, Inf, and boolean values cleanly.
*   **Reasoning Benchmark Extraction Hardening**: Refactored chart data extraction into `extract_reasoning_acc_data(df)` with scalar loc resolution, preventing `KeyError` or duplicate-column boolean mask crashes.
*   **Test Isolation & Background Process Prevention**: Configured `StreamlitMock.button` in `test_dashboard.py` to return `False`, preventing test module imports from accidentally spawning background `run_suite.py` benchmark processes.

### Removed
*   **Dead Code Elimination**: Deleted redundant `url_validation.py` duplicate file in favor of centralized `utils.py` (PR #71 / Issue #79).
*   **Unused Imports**: Cleaned up unused top-level `urllib.parse` and `re` imports, and redundant inner `plotly.graph_objects` import in `dashboard.py` (PR #84 / Issue #83).

### Dependencies
*   **Requests Upgrade**: Bumped `requests` dependency to `>=2.34.2` (PR #68).
*   **Streamlit Upgrade**: Bumped `streamlit` dependency to `>=1.63.0` (PR #77).

## [2026-07-08] - Session Summary

### Added
*   **KLD Benchmarking Utility**: Created [kld_benchmark.py](kld_benchmark.py) to calculate and compare Kullback-Leibler (KL) Divergence, Perplexity (PPL), and top-token match rates of quantized KV caches (`q8_0`, `q5_1`, `q4_0`) against an `f16` baseline.
*   **Test Runner Script**: Created [run-server-tests.sh](llama.cpp/run-server-tests.sh) to automate running server unit tests on a non-conflicting port (`58080`).
*   **Unit Tests**: Added `test_router_global_preset_inheritance` in [test_router.py](llama.cpp/tools/server/tests/unit/test_router.py) to verify wildcard parameter inheritance and overrides.

### Optimized
*   **Asymmetrical Dual-GPU Presets**: Balanced weights and primary calculations across the RTX 3090 (24GB) and RTX 3080 (20GB). Swapped presets under `[*]` in [model_presets.ini](llama.cpp/profiles/model_presets.ini) to align with CUDA's native performance-based device ordering:
    *   `main-gpu = 0` (RTX 3090 handles primary logit/prefill calculations).
    *   `tensor-split = 28,14` (Loads 28 parts of layers on the 3090 and 14 parts on the 3080).
*   **Build Automation**: Updated [build_llama.sh](build_llama.sh) to compile the native `llama-perplexity` binary automatically alongside the server.

### Fixed
*   **Production-Grade Systemd Service**: Rewrote [llama-router.service](llama-router.service) to resolve port collision races and unclean shutdowns:
    *   Removed hacky `ExecStop=/bin/pkill llama-server`.
    *   Enabled `KillMode=control-group` to let systemd manage the process tree naturally.
    *   Added `TimeoutStopSec=10` and `RestartSec=2` to ensure fast, reliable service restarts.
*   **GPU Environment Reordering**: Cleaned up the `CUDA_VISIBLE_DEVICES` hacks from launch scripts to avoid conflict with CUDA's default device sorting.
