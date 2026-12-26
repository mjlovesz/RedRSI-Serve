# Public accuracy fallback dataset

`gsm8k_test.jsonl` is the 1,319-question test split of GSM8K from
`openai/grade-school-math` at commit
`3101c7d5072418e28b9008a6636bde82a006892c`:

- source path: `grade_school_math/data/test.jsonl`
- URL: https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl
- SHA-256: `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`
- license: MIT (see `GSM8K_LICENSE.txt`)

It is an **optional coarse task-accuracy fallback**, not a leaderboard score and
not a replacement for the fixed golden numerical screen. It is only consulted
when `_run_golden_accuracy` fails with a tolerance-based numerical reason
(`Precision degradation blocked:` or `Speculative precision gate failed`).
Hard failures such as HTTP errors, malformed output, NaN/Inf, repetition
collapse or strict byte-exact mismatch remain hard failures.

Use from the repository root:

```bash
./redrsi-serve start ... \
  --public-accuracy-dataset references/public_accuracy/gsm8k_test.jsonl \
  --public-accuracy-limit 200
```

`--public-accuracy-limit 0` uses all 1,319 rows (slower). The default 200 is a
deterministic first-200 slice for a quick second opinion. The baseline public
score is measured once at baseline lock and stored in
`public_accuracy_reference.json`; a fallback run compares the candidate against
it with a default 1.0 percentage-point allowed drop
(`--public-accuracy-max-drop-pct`). Errors in the public evaluation make the
fallback fail (no rescue).
