# Candidate priority (shadow v1.1)

This is the optional candidate-ordering layer described in design §4.4.9.
It is **shadow-only**: the active hot/cold tiers, shortest-service-time choice,
60-second aging, all gates, promotion and rollback are unchanged. There is no
active reordering, exploration quota, or actual duplicate blocking yet.

Enable it with the default `--priority-mode shadow`; use `--priority-mode off`
to disable the bookkeeping. The selected mode is recorded in
`search_protocol.json`.

## Shadow data is a sidecar, never research input

Shadow records do **not** enter `eval_telemetry`, `trial_record`, an Agent's
`runtime_overview`, feedback, or the GPU queue state. They live only in:

- `priority_records.jsonl` — one complete `PriorityRecord` per candidate,
  including the decision-level fields (`decision_id`, original/shadow choice,
  reorder opportunity, fixed reason);
- `priority_outcomes.jsonl` — the selected candidate's actual outcome linked by
  `decision_id`, `req_id`, `proposal_id`, `trial_id` and `seq_id`;
- a summary `priority_shadow` event in `scheduler_events.jsonl`.

The scheduler attaches a done-callback after its original choice is made; a
shadow write failure cannot block or change a trial. On resume, legacy
`priority_record` copies in persisted ledgers are scrubbed before the board can
build an Agent snapshot.

## Which historical samples count

For this version the single success event is
`ADOPT_MAX_THROUGHPUT`: a valid end-to-end measurement that becomes `ADOPT`
under the frozen adoption contract. `success_probability_lower` and
`gain_conditional_pct` therefore answer the same adoption question. There is
no `MIN_TTFT`, `MIN_TPOT` or weighted `BALANCED` objective in v1.23.

`classify_priority_observation()` applies one rule everywhere:

- eligible: ADOPT, valid MEASURED REJECT/RESERVE, candidate-caused ERROR or
  TIMEOUT/REJECT; only ADOPT is a positive observation;
- excluded: INVALID, ISOLATE (pending attribution), screening-only, and
  pre-device implementation exits such as precheck/compile/unit-test rejects;
- missing or unrecognised structured outcomes are excluded rather than guessed.

RESERVE is a valid *negative* adoption observation (the candidate was not
adopted); it must not be silently removed. Exclusions are counted in
`eligible_sample_n_global`, `excluded_sample_n_global` and
`exclusion_reasons_global`. Both the global prior and the role/target-family
stratum use the same eligible set.

Records also carry the separate `confirmed` state and `adoption_path`
(`first_feasible`, `gain_qualified`, `adaptive_provisional`) so adaptive
provisional adoptions and the first-feasible exception are not lost while
computing `P(ADOPT | evidence)`.

## Scoring inputs

- `point_key` covers the frozen work point, request shape, cache and timing
  contract, SLO, effective thresholds and the now-resumable benchmark policy.
- `evidence_version` adds base commit/champion, ready-profile digest and a
  stable relevant-facts digest. The facts digest excludes the candidate's own
  fingerprint, excludes invalid observations, strips seq/trial/round IDs and
  deduplicates identical facts.
- A ready profile must also match the current input/output/request shape; a
  missing OperatingPoint or incomplete restored history leaves the score
  `null` (`missing_fields`, `calibration_eligible=false`).
- `success_probability_lower` is a one-sided Wilson lower bound over the
  shrunken role/target-family stratum. `gain_conditional_pct` is the median
  realised accepted gain in that stratum (global accepted median as fallback),
  not a claim of an expected value.
- `cost_estimate_sec` comes from the scheduler's observed-service EWMA or its
  default, and the record says which (`cost_source`), how many EWMA updates it
  has seen (`cost_sample_n`) and its model version. The native EWMA also sees
  quick exits; this is recorded as a known limitation, not calibrated cost.

`priority_score = success_probability_lower × gain_conditional_pct /
max(1, cost_estimate_sec)`.

## Shadow opportunity and ordering

The shadow may rank only an unprotected, reorderable hot pool. Aged hot work,
aged cold work that meets its native condition, any operator probe, a cold /
non-hot native path and a pool with fewer than two comparable candidates all
produce `reorder_opportunity=false` with a `fixed_reason` (and
`aging_override` where relevant). `eligible_count` is zero in those cases.

Within an opportunity, the original SJF order is recorded as `original_rank`.
Only scored candidates are sorted by score, lower cost, then original rank.
A candidate without a score keeps its original slot; missing scores never drift
to the end globally. `shadow_choice_req_id` always uses the same `req_id`
namespace as the original choice, and `shadow_top1_changed` records whether
the shadow would actually pick differently. A unique candidate is never an
opportunity.

## Duplicate observations

`would_skip` / `duplicate_of` record whether an eligible terminal observation
with the same patch proxy and evidence version exists. Outcomes come from the
independent `priority_outcomes.jsonl` index; an old embedded PriorityRecord is
still readable (including `trial_record.priority_record`) for audit. INVALID,
ISOLATE and other excluded observations never set `would_skip`. This is an
observation only; the existing exact-fingerprint gate and all active paths are
unchanged.

## Known v1.1 limits

- `semantic_key` and `change_digest` are both the normalized-fingerprint
  proxy (`normalized_fingerprint_proxy_v1`). True semantic equivalence and
  effective-change digests are not implemented.
- Evidence is a role/target-family proxy, not a per-hypothesis causal graph;
  re-open eligibility is not a separate active decision yet.
- Cost / probability models are empirical first estimators. The native
  scheduler EWMA includes some quick exits and recovery time; the score must
  not be presented as calibrated.
- `engineering_repair` lineage is still a provisional same-target preflight
  retry label; plan.json and TrialRecord.parent_ids now carry it, but active
  inheritance remains off.
- `active`, exploration quota, actual evidence-version duplicate blocking and
  the full cost decomposition remain calibration work.
- Full history is rebuilt from `attempts.jsonl` on resume; if that journal is
  missing/corrupt, the record is explicitly marked incomplete and not scored.
