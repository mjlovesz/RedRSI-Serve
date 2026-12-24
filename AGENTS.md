# RedRSI-Serve — AI Agent One-Click Reproduction Protocol (`AGENTS.md`)

This file is the machine-readable operating interface for coding agents (**Claude Code**, **Codex**, **Cursor**, **Antigravity**, **DeepSeek Harness**, etc.) to reproduce **RedRSI-Serve** deterministically in one session.

> **Hard Guardrails**
> - Do **not** modify `tests/`, `engines/verify_lossless.py`, or any golden reference files.
> - Do **not** print or commit raw API keys (`.redrsi.env` is gitignored).
> - Report **only** verified numbers read directly from `runs/latest/shared_board.json` or the ablation JSON output; never invent metrics.

---

## Deterministic 4-Step State Machine

### Step 0 — 0-GPU Control-Plane Verification (Always Run First, ~15s)

Run the built-in standard-library test suite (zero external `pip` dependencies):

```bash
PYTHONPATH=. python3 -m unittest discover -s tests
./redrsi-serve demo --once
```

- **Pass criteria**: Both commands exit `0` (`unittest` prints `OK`, `demo --once` renders the TUI frame and writes `runs/latest/shared_board.json`).
- If Step 0 fails, stop and report the exact traceback.

---

### Step 1 — Machine-Readable Environment Probe (`doctor --json`)

Run the preflight doctor to discover GPU/NPU hardware, installed serving engine (`sglang` / `vllm` / `vllm-ascend`), LLM API configuration, disk headroom, and active locks:

```bash
./redrsi-serve doctor --json \
  ${MODEL_PATH:+--model "$MODEL_PATH"} \
  --check-api
```

Inspect the returned JSON fields:
- `accelerator.has_accelerator`: `true` if NVIDIA GPU, Huawei Ascend NPU, or AMD ROCm is detected.
- `engines.recommended_engine_kind`: `"sglang"` or `"vllm"` (used for both CUDA vLLM and Ascend vLLM-Ascend).
- `llm_api.configured` & `llm_api.reachable`: Whether `.redrsi.env` (or shell env) has a valid OpenAI-compatible solver endpoint.
- `accelerator_lock.held`: If `true`, another controller owns the pod's accelerators — run `./redrsi-serve stop` first.
- `missing_for_live_rsi`: Exact list of missing prerequisites.

**Branching Rules:**
1. **No GPU/NPU (`accelerator.has_accelerator == false`)**:
   - Step 0 already completed the 0-GPU showcase (`runs/latest/shared_board.json`). Stop here and emit the Step 3 verdict with `"mode": "0-gpu-demo"`.
2. **User requested Scenario 3-Way Ablation (`Track B`)**:
   - Requires `ready_for.ablation_3way == true` and a valid `MODEL_PATH` (does **not** require `OPENAI_API_KEY`). Proceed to **Step 2B**.
3. **Live Autonomous RSI Optimization (`Track A`, default on GPU/NPU pods)**:
   - Requires `ready_for.live_rsi == true`.
   - If `missing_for_live_rsi` is non-empty (for example `OPENAI_API_KEY` or `model_path(--model)`), **stop and ask the user ONLY for the missing fields** (do not guess credentials or fabricate a fake model directory).
   - Once provided, write `.redrsi.env` (only if missing) and re-run `./redrsi-serve doctor --json --model "$MODEL_PATH" --check-api` to confirm `ready_for.live_rsi == true`, then proceed to **Step 2A**.

---

### Step 2A — Track A: Run Live Autonomous RSI Optimization

> **RunSpec 1.3 campaigns first:** follow [`skills/redrsi-run-spec/SKILL.md`](skills/redrsi-run-spec/SKILL.md) for the agent-facing workflow: inspect the environment, derive the campaign C, show the RunSpec summary and get explicit user confirmation, then pass the frozen JSON with `--run-spec`. The flag-only command below is the legacy native path when no RunSpec is intended.

Start from the unmodified minimal baseline (`--minimal-baseline`, `1.00x`) using the pod's installed engine snapshot (`--engine-src auto`, leaves global `site-packages` untouched):

```bash
./redrsi-serve start \
  --model "$MODEL_PATH" \
  --engine-src auto \
  --engine-kind "${ENGINE_KIND:-auto}" \
  --minimal-baseline \
  --allow-cold-restart \
  --max-minutes "${MAX_MINUTES:-30}" \
  --daemon
```

**Headless Monitoring Loop (No TTY Required):**
Poll every 30–60 seconds until `status` in `runs/latest/shared_board.json` becomes a terminal state (`"stopped"`, `"converged"`, or `"stopped_error"`), or until the user's requested trial/time budget is reached:

```bash
./redrsi-serve tui --once
python3 -c 'import json; b=json.load(open("runs/latest/shared_board.json")); print(b.get("status"), "base=", b.get("baseline_tok_s"), "best=", b.get("current_best_tok_s"), "accepted=", len(b.get("accepted_ledger", [])), "rejected=", b.get("rejected_count", 0))'
```

**Optional Outer-Loop Distillation & Graceful Shutdown:**
```bash
./redrsi-serve evolve --run-dir runs/latest
./redrsi-serve stop
```

---

### Step 2B — Track B: Reproduce Published Scenario 3-Way Controlled Ablation

List all 8 pre-packaged scenario releases under `engines/releases/`:

```bash
python3 engines/run_3way_ablation.py --list
```

Run the controlled 3-way ablation (`minimal` vs. `vanilla-engine` vs. `full` patched engine) with deterministic `temperature=0.0` golden parity verification:

```bash
python3 engines/run_3way_ablation.py \
  --scenario "${SCENARIO:-sglang-8xH800-Qwen-27B}" \
  --model-path "$MODEL_PATH" \
  --output-json runs/ablation_result.json
```

---

### Step 3 — Return Machine-Readable Verdict

Read the final artifact (`runs/latest/shared_board.json` for Track A / 0-GPU Demo, or `runs/ablation_result.json` for Track B) and return a concise JSON summary:

```json
{
  "mode": "live_rsi | 3way_ablation | 0-gpu-demo",
  "status": "converged | stopped | stopped_error | demo_ok",
  "hardware": "<from doctor.accelerator.count + name>",
  "engine": "<sglang | vllm | vllm-ascend>",
  "unit_tests_passed": true,
  "baseline_tok_s": 0.0,
  "best_tok_s": 0.0,
  "speedup_x": 1.0,
  "accepted_trials": 0,
  "rejected_trials": 0,
  "gpu_busy_ratio_pct": 0.0,
  "lossless_verified": true,
  "run_dir_or_report": "runs/latest/shared_board.json"
}
```

**Field Mapping Reference:**
- **Track A (`runs/latest/shared_board.json`)**:
  - `baseline_tok_s` ← `baseline_tok_s`
  - `best_tok_s` ← `current_best_tok_s`
  - `speedup_x` ← `round(current_best_tok_s / baseline_tok_s, 2)` (or `1 + cumulative_speedup_pct / 100`)
  - `accepted_trials` ← `len(accepted_ledger)`
  - `rejected_trials` ← `rejected_count`
  - `gpu_busy_ratio_pct` ← `gpu_lock.gpu_busy_ratio_pct`
- **Track B (`runs/ablation_result.json`)**:
  - `baseline_tok_s` ← `summary.minimal_tok_s`
  - `best_tok_s` ← `summary.full_openrsi_tok_s`
  - `speedup_x` ← `summary.speedup_a_vs_minimal_deploy` (also report `summary.speedup_b_vs_vanilla_engine`)
  - `lossless_verified` ← `summary.lossless_passed`

---

## Fast Troubleshooting Table

| Symptom | Diagnostic Command | Action |
| :--- | :--- | :--- |
| `Another RedRSI-Serve controller owns this pod's accelerators` | `./redrsi-serve doctor --json` | Run `./redrsi-serve stop`, wait 3s, re-run `doctor` |
| `status == "stopped_error"` during bootstrap | `tail -n 60 runs/latest/daemon.log` and `tail -n 60 runs/latest/engine-*.log` | Check OOM / missing `--engine-kind vllm` on vLLM or Ascend pods |
| LLM API timeout or `401 Unauthorized` | `./redrsi-serve doctor --check-api` | Verify `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL` in `.redrsi.env` |
| Air-gapped / offline pod cannot reach GitHub | `./redrsi-serve start --engine-src auto ...` | Keep `--engine-src auto`; it snapshots the installed package locally with zero internet access |
