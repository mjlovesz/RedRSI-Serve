# RedRSI fixed-concurrency runs · RunSpec 1.3

Agent-facing procedure and confirmation gate: [`skills/redrsi-run-spec/SKILL.md`](../skills/redrsi-run-spec/SKILL.md). This file is the field/schema reference; it is not an instruction prompt.

A run optimizes one fixed closed-loop client concurrency C. The outer workflow derives C
for this campaign from the capacity estimate and existing external measurements, freezes
it in the RunSpec, validates the selected revision at the specified rate Q with its own
tool, and decides whether to start a new run. Q is independent of the measured completion
rate.

## Start and resume

```bash
./redrsi-serve start --model "$MODEL_PATH" --run-spec examples/run_spec.example.json
```

Use the usual backend launch arguments. Match the declared admission per replica and
expected serving width to the actual deployment. A new run without `--run-spec` uses
the native path. Resume with `--resume-dir` only at the original operating point.
A new C, sample count, input or deployment needs a fresh baseline and run directory.

- `operating_point.client_concurrency` is required and is the C chosen for this campaign.
  The request count N defaults to 5C and can be set to another positive integer. Keep N
  and the input order constant within a comparison.
- `slo.watermark` requires `p50_ttft_ms` and `avg_tpot_ms`. Both limits are inclusive and
  fixed. Tail metrics are diagnostic. Optional `qps_per_card_min` provides a planning
  reference. This new schema is RunSpec 1.3; 1.2 is not accepted.
- Keep the native quality check. Count all requests, including refusals. Check
  evidence before scoring. A verified service refusal is a measured rejection.
  Corrupt evidence is `INVALID`, ambiguous failures are `ISOLATE` and candidate
  implementation failures are `ERROR`.

## Compare and confirm

Three baseline windows establish the reference. If all three meet both limits, the
baseline is a feasible reference and later candidates must beat it by the gain threshold.
If any window exceeds a limit, the baseline is only an infeasible reference and the first
feasible candidate may proceed to confirmation. For still-infeasible exploration,
`track_regression_cap_pct` bounds drain regression relative to the frozen entry
measurement. The default is 25 and zero is valid. This never relaxes a latency limit.

Use native `latency_ms` for the whole window. The report calls this value `drain_ms`.
Reject inconsistent aliases as invalid evidence. For repeated windows, compare median
drain and check both latency limits in every window. The first feasible revision
requires independent confirmation. Subsequent candidates must also beat the current
calibrated reference by the gain threshold in both blocks. A borderline first block
can receive one new screen before a separate confirmation. No confirmation is retried.

A small positive gain or promising near miss can be a `RESERVE`. Restore the live
version and retain the exploration reference when available. Count the completed
trial once against the stage budget without a negative expert outcome.

## Read the result

`stage_report.json` records the current commit, fixed operating point, workload,
measured performance, latency margins, counters, drift and stop reason. Read
`internal_feasible` together with `promotion_blocked` and `accepted_count`.
A feasible baseline can have zero adoptions. External acceptance and next-stage
configuration belong to the outer workflow.

`stage_report.json` also exposes `capacity_frontier`: the entry and champion
references plus up to two measured, quality-passed, watermark-feasible candidates
that are non-dominated on `drain_ms` and the two watermark ratios using the
frozen OperatingPoint `g` / `eps` noise tolerance. These are closed-loop
candidate-selection evidence only (including feasible REJECTs), not a
Q result. The outer `CapacityPlan.shortlist` freezes them, re-deploys any reserve,
and requires fresh open-arrival confirmation before a `CapacityReport`.

## Offline checks

```bash
python3 -m unittest discover -s checks
python3 -m unittest discover -s tests
```

## Outer capacity evidence

`redrsi_serve.outer_capacity` implements the red-teng outer controller's pure
checks. It does not change the inner RunSpec or board: it accepts an
already-measured open-arrival window summary and validates it against a
`CapacityPlan` and the same watermark.

- `validate_capacity_plan(plan)` checks the required search/stage thresholds.
- `evaluate_capacity_window(window, plan=..., watermark=...)` returns
  PASS, FAIL or INVALID for one final window.
- `confirm_capacity_point(windows, ...)` requires independent windows and
  returns the lower completed QPS.
- `next_capacity_probe(plan, observations)` returns the next Q or a terminal
  search state.
- `build_capacity_report(plan, confirmed=..., failed_qps=..., holdout=...)`
  keeps planned Q, search-completed QPS and delivered QPS separate.

See `examples/capacity_plan.example.json` for the plan fields. Load generation is
outside the module; the plan and window evidence must come from the external test
project. AIPerf is the default open-arrival tool (it is not bundled here). This repo
does not implement C selection; C is an outer-workflow choice from an existing
capacity report or an initial estimate.
