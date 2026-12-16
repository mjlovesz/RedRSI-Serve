# RedRSI-Serve Codebase Architecture

RedRSI-Serve is organized as a **layered, zero-external-dependency Python package** (`redrsi_serve/`) whose subpackages directly mirror the four subsystems of the Technical Report (Section 3 & Section 4, Figure 3).

```text
redrsi_serve/
├── run.py                          # Unified CLI entrypoint (`start`, `doctor`, `tui`, `web`, `demo`, `evolve`, `stop`)
├── doctor.py                       # Preflight environment & AI-agent JSON readiness probe
├── board.py                        # Thread-safe `SharedOptimizationBoard` (facade re-exporting `governance/*`)
├── scheduler_and_agents.py         # Backward-compatible facade re-exporting `orchestration/*`
├── engine.py                       # `ResidentSGLangEngine` composed from `runtime/*` mixins (facade)
├── nested_workflow.py              # `ParallelNestedWorkflowRunner` (6-step per-agent inner workflow)
│
├── governance/                     # Layer 1 — Zero-Trust Contracts, Write Sandbox & Roofline (§4.1)
│   ├── contracts.py                # Typed data contracts (`FileEdit`, `PatchRequest`, `AttemptRecord`, `ActiveClaim`)
│   ├── sandbox.py                  # Engine-only write ACLs, AST symbol fences, model/engine graph introspector
│   └── roofline.py                 # Analytical heterogeneous accelerator Speed-of-Light (Roofline) model
│
├── orchestration/                  # Layer 2 — Multi-Agent Workflows & Verification Task Scheduler (§3.2–§3.4, §4.2)
│   ├── llm_client.py               # Zero-dependency OpenAI-compatible solver client & JSON proposal extractor
│   ├── scheduler.py                # Duration-aware SJF + linear aging `CentralGPUScheduler` & CPU precheck pool
│   ├── team.py                     # Concurrent specialist team specs, role prompts, & `AgentTeamManager`
│   └── workflow_helpers.py         # `ThreadSafeTaskNotes`, workload diagnostics, & source-span inspector
│
├── runtime/                        # Layer 3 — RSI-Adapted Serving Engine Runtime (§4.3)
│   ├── hardware.py                 # GPU/NPU/ROCm discovery, serving Python resolution, HTTP/network helpers
│   ├── workspace.py                # `EngineWorkspaceMixin`: isolated git worktrees, peer SSH sync, CPU compile
│   ├── lifecycle.py                # `EngineLifecycleMixin`: worker launch/stop, IPC resident weight-cache daemon
│   ├── evaluation.py               # `EngineEvaluationMixin`: two-level golden lossless gate (Δp) & speed sweeps
│   ├── hotswap.py                  # `EngineHotSwapMixin`: Tier-1/2/3 hot-swap routing & git commit/revert
│   └── profiling.py                # `EngineProfilingMixin`: stage waterfall & hardware hotspot trace attribution
│
├── data/                           # Static packaged assets (no inline HTML blobs in Python)
│   ├── workflow_policy.json        # Universal 6-step workflow policy defaults
│   └── observatory.html            # Bilingual Web Observatory frontend template
│
└── Supporting Modules
    ├── workflow_evolution.py       # Inner-loop dynamic agent spawning/pruning (`+Add / -Prune`)
    ├── outer_evolution.py          # Outer-loop Pareto trajectory auditing & scoped Markdown KB distillation
    ├── skills_kb.py                # Hardware-scoped Markdown experience memory
    ├── engine_taxonomy.py          # AST-based Tier-1/2/3 modification classifier
    ├── sglang_hot_hook.py          # SGLang ZMQ worker hot-swap hook
    ├── vllm_entrypoint.py          # Authenticated `/orsi/control` vLLM API server wrapper
    ├── vllm_worker_extension.py    # vLLM / vLLM-Ascend `RSIWorkerExtension`
    ├── investigator.py             # Bounded ReAct code investigator & task notes
    ├── analysis_artifacts.py       # ott6: Persistent analysis_report/analysis_plan (diagnosis report + analysis plan) for Web/TUI/site UI
    ├── bootstrap.py                # Autonomous startup failure recovery
    ├── reference_pack.py           # Immutable golden numerical reference serialization
    ├── operator_probe.py           # Graph-replay resident micro-operator diagnostic
    ├── async_benchmark.py          # Asyncio HTTP/1.1 bounded-concurrency load generator
    ├── agent_session_bench.py      # Multi-turn multimodal agent session benchmark
    ├── gui.py / web_dashboard.py   # Bilingual Terminal Kanban TUI & Web Observatory server
    └── demo.py                     # 0-GPU showcase generator
```

## Design Principles

1. **Strict Separation of Concerns**:
   - **`governance/`** is pure CPU logic with zero subprocess or network side effects (contracts, AST fences, roofline math).
   - **`orchestration/`** owns concurrency, LLM communication, SJF verification scheduling, and specialist fleet lifecycle without touching engine internals.
   - **`runtime/`** isolates process management, distributed IPC caching, hot-swap execution, and numerical verification into orthogonal mixins composed into `ResidentSGLangEngine`.
   - **Static Frontend Isolation**: The Web Observatory UI lives in `redrsi_serve/data/observatory.html` instead of inside Python source.
2. **Facade Pattern for 100% Backward Compatibility**:
   - Top-level modules (`redrsi_serve.board`, `redrsi_serve.scheduler_and_agents`, `redrsi_serve.engine`, `redrsi_serve.nested_workflow`) remain stable public facades re-exporting symbols from their respective subpackages, ensuring zero breakage for downstream scripts and all 120+ unit tests.
3. **Zero Mandatory Third-Party Dependencies**:
   - Every layer above uses only the Python ($\ge 3.9$) standard library (`dependencies = []` in `pyproject.toml`), allowing drop-in deployment on air-gapped NVIDIA GPU and Huawei Ascend NPU pods.
