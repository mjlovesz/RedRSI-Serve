# 红藤 3.0 RunSpec and OperatingPoint (v1.1 implementation)

The v1.1 design adds a frozen contract around the existing RedRSI-Serve trial loop. All new
logic is stdlib-only and lives in `redrsi_serve/run_spec.py`; the live controller, scheduler
and hot-swap transaction consume it.

## Start a stage

```bash
./redrsi-serve start --model "$MODEL_PATH" \
  --run-spec examples/run_spec.example.json \
  --entry-calibration run_dir/entry_calibration.json \
  --external-check run_dir/external_check.json
```

* The RunSpec (SLO, workload, operating point, gates, budget) is validated, copied verbatim
  to `<run-dir>/run_spec.json` and pinned on the shared board (`board.run_spec` / `board.slo`
  / `board.gates`).  Agents can read it through `snapshot_for_agent()["run_spec"]` but have no
  mutation path.  `board.set_run_spec()` is the only writer.
* The RunSpec's operating-point declaration overrides the legacy benchmark flags:
  `client_concurrency` → `--speed-concurrency`, `requests` → `--speed-requests`,
  `workload.isl/osl` → prompt/output lengths, `ignore_eos` is passed to the streaming client.
  The default admission cap is set to `admission_per_replica` when `--launch-json` did not
  explicitly provide it, and the working-point launch keys are added to the existing
  `ORSI_FORBIDDEN_LAUNCH_KEYS` sandbox fence.
* After the baseline lock, `<run-dir>/operating_point.json` is written and
  `board.operating_point` holds the measured serving width, noise gates (`cv_req`, `cv_run`,
  `g`, `eps`, `drift_threshold`, `n_repeats`), effective SLO, champion snapshot and calibration
  state.  The baseline full workload is repeated three times when a RunSpec is active so that
  `cv_run` has a real distribution.
* `--entry-calibration` (or `<run-dir>/entry_calibration.json`) is read-only.  It may carry
  `watermark_mode`, `offset`, `calibration_id`, `stable`, `same_protocol`; missing/unstable
  calibration defaults to `track` and is marked `pending_external_validation`.
* `--external-check` (or `<run-dir>/external_check.json`) is read-only and only affects the
  stage-exit `StageReport.verdict` (PASS / CONTINUE / DEMOTE); without it the verdict stays
  null and `stage_status` is `pending_external_validation`.

## Measurement and gate

* `async_benchmark.run_requests(..., stream=True)` parses SGLang `/generate` and OpenAI-style
  `/v1/completions` SSE.  Per request it records TTFT, observed token-interval list, TPOT,
  token count, cached tokens and timelines; `async_benchmark.summarize_request_samples`
  aggregates p50 TTFT, average ITL, ITL p99, average/p95 TPOT.  The old
  `e2e_p50 / out_len` TPOT proxy is no longer emitted.
* Every window is bound to the frozen input bank: per-prompt SHA-256 hashes and an
  `input_order_digest` are recorded, and `instrument_self_check` rejects a changed/reordered
  bank, prompt/output length mismatches, missing cache-hit evidence or non-zero cache hits in
  a no-cache contract.  SGLang requests carry a unique per-request `cache_salt` so the zero-
  hit check cannot be defeated by prefix-cache reuse between requests.
* Merged SSE frames never get invented per-token timestamps: ITL p99 (and exact ITL) is left
  unavailable with a reason, while TPOT remains measurable from the first/last token timestamp
  and the engine-reported token count (design §4.4.5).
* Every full measurement is written to `<run-dir>/samples/*.jsonl` and
  `<run-dir>/trial_records.jsonl` (Appendix A.3 fields).
* Goodput contracts evaluate **every** tier separately (`evaluate_watermark_decision()["tiers"]`):
  per-request joint TTFT/TPOT eligibility gives tier pass counts and `tier_goodput`; each
  feasible tier's best snapshot and score are kept in `operating_point.tier_bests`.
* `evaluate_watermark_decision()` computes `viol = max(measured / effective limit)` over the
  capacity contract (`p50_ttft_ms`, `avg_tpot_ms`) or the primary goodput tier
  (`p95_ttft_ms`, `p95_tpot_ms`), then applies the frozen `g` gain gate and track/enforce
  branches.  A qualifying candidate must reproduce in an independent confirmation window;
  only then does hotswap commit and the board update the champion snapshot.
* Network/instrument failures (missing streaming metrics, failed self-check, sample count
  mismatch) are recorded in `board.invalid_ledger`, not `rejected_ledger`, not no-adopt and
  not expert negative feedback.  They charge the per-candidate / per-working-point retry
  budget (`budget.max_invalid_retries`) and pause the working point when exhausted.
* Candidate-attributable failures are marked `ERROR`; screening-only failures are marked
  `SCREENING`; neither increments the no-adopt counter.
* `board.drift_pct_record[]` stores triggered champion re-tests (stagnation doctor flag,
  cv_run window > 2× baseline, or the `drift_backstop_trials` fallback).  A drifting or
  no-longer-feasible champion sets `board.drift_alarm` / `board.promotion_blocked`.
* `async_benchmark.run_open_loop_requests` implements the pre-scheduled fixed-rate arrival
  stream (TTFT from planned arrival, send lag, queue-growth slope, goodput tiers).  When a
  RunSpec declares `open_loop`, a candidate that passes the watermark + independent
  confirmation is also qualified in an open-arrival window (last sample count, at
  initial_qps). Its measured request count and errors are recorded separately. Queue
  growth over the configured maximum rejects the candidate. See the evidence rules below.

### v1.1.1 acceptance and recovery

* A feasible baseline sets a score floor in both calibration modes. Only the first
  feasible transition from a measured infeasible incumbent in track mode bypasses the gain gate.
* Each raw baseline, trial, confirmation and drift window must have complete streaming,
  count, input-order, duration and cache evidence. The open-arrival schedule is checked
  independently using the requested number of cyclic frozen inputs. A declared open-loop
  block defaults to required. Set required_for_delivery to false to opt out explicitly.
* The intersection of the tiers passing the primary block, independent confirmation and
  required open-arrival check is recorded as confirmed_tiers. Goodput scores use the
  confirmation block. Baseline entries are marked with origin=baseline.
* A secondary-only win is recorded as TIER_BEST in tier_win_ledger. The accepted branch,
  runtime configuration and primary champion stay unchanged. Inspect the recorded git_ref
  with git show, or use git worktree add --detach <new-dir> <git_ref> in the engine repo
  to recover the source and both orsi_accepted_*.json launch snapshots.
* Offline regression suite from the repository root: python -m unittest discover -s checks -v

### v1.1.2 request failures and evidence

* A measured HTTP 408, 429 or 5xx from the tested endpoint with intact request
  accounting fails the service gate. The trial is MEASURED / REJECT, increments
  no-adopt once and does not consume the INVALID retry budget. A refusal can
  have zero output and no model timestamps. No percentile over partial successes is reported.
* Transport resets, protocol errors, inconsistent counters, missing inputs,
  corrupted timing or incomplete success evidence are INVALID. A client-only
  timeout, ambiguous HTTP response or incomplete generation is ISOLATE until
  attribution. The isolated ledger holds the fingerprint across resume in this
  working point. Other candidates can proceed. Neither outcome trains negative
  expert feedback. Confirmed candidate build or quality failures remain ERROR.
* The same precedence applies across repeats. Invalid evidence takes priority,
  then unresolved attribution, then confirmed service failures. The trial records
  the affected window and phase, requests, errors, error types, sample paths,
  and separate block totals. Open-loop failures use the actual arrival schedule.
* The original workload and promotion rules still apply. Baseline calibration
  requires clean full windows and a failed incumbent retest still blocks promotion.
## Stage exit

`<run-dir>/stage_report.json` (Appendix A.4) is written when the controller exits.  When a
PASS verdict has at least 30% minimum watermark margin, `<run-dir>/next_stage_run_spec.json`
contains a new RunSpec with `client_concurrency = ceil(1.25 × C)` rounded to the replica
admission, **not started by this process**.  Otherwise no next-stage file is produced.
