# RedRSI fixed-concurrency runs · RunSpec 1.3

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

## Offline checks

```bash
python3 -m unittest discover -s checks
python3 -m unittest discover -s tests
```
