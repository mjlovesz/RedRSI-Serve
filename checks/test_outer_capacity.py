"""Checks for the red-teng outer capacity controller's pure evidence logic."""

import copy
import unittest

from redrsi_serve.outer_capacity import (
    CapacityPlanError,
    build_capacity_report,
    confirm_capacity_point,
    evaluate_capacity_window,
    next_capacity_probe,
    validate_capacity_plan,
)


PLAN = {
    "plan_version": "1.0",
    "arrival": {"kind": "constant", "unit": "requests_per_second"},
    "search": {"minimum": 0.02, "start": 0.05, "maximum": 0.10,
               "step": 0.01, "resolution": 0.005},
    "stages": {"pilot": 2, "repeat": 4, "final": 8},
    "stability": {"min_release_span_s": 120, "independent_windows": 2,
                  "max_send_rate_error_pct": 2, "max_p95_send_lag_ms": 50,
                  "max_queue_growth_rps": 0.01, "max_ttft_growth_ms": 50,
                  "min_completion_fraction": 0.95, "max_kv_fallbacks": 0},
    "holdout": {"windows": 2},
}
WATERMARK = {"p50_ttft_ms": 420, "avg_tpot_ms": 12}


def window(window_id="w1", ref="samples-1", **changes):
    w = {
        "window_id": window_id, "samples_ref": ref, "stage": "final",
        "target_qps": 0.05, "planned": 8, "sent_count": 8,
        "succeeded": 8, "failed": 0, "sent_qps": 0.05,
        "release_span_s": 140.0, "p95_send_lag_ms": 10.0,
        "completed_qps": 0.05, "p50_ttft_ms": 300.0,
        "avg_tpot_ms": 10.0, "ttft_growth_ms": 20.0,
        "queue_growth_rps": 0.005, "kv_fallbacks": 0,
        "evidence_valid": True, "contract_ok": True,
    }
    w.update(changes)
    return w


class OuterCapacityTests(unittest.TestCase):
    def test_plan_required_values(self):
        self.assertEqual(validate_capacity_plan(copy.deepcopy(PLAN)), validate_capacity_plan(PLAN))
        for mutate in (
            lambda p: p["search"].update(minimum=0.2),
            lambda p: p["search"].update(start=0.11),
            lambda p: p["search"].update(resolution=0),
            lambda p: p["stages"].update(repeat=2),
            lambda p: p["stability"].update(independent_windows=1),
            lambda p: p["arrival"].update(kind="poisson"),
        ):
            p = copy.deepcopy(PLAN)
            mutate(p)
            with self.subTest(mutate=mutate), self.assertRaises(CapacityPlanError):
                validate_capacity_plan(p)

    def test_window_passes_and_equal_limit_is_allowed(self):
        result = evaluate_capacity_window(window(p50_ttft_ms=420), plan=PLAN, watermark=WATERMARK)
        self.assertEqual(result["status"], "PASS")
        self.assertTrue(result["eligible"])
        self.assertEqual(result["viol"], 1.0)
        self.assertEqual(evaluate_capacity_window(window(p50_ttft_ms=420.01),
                                                  plan=PLAN, watermark=WATERMARK)["status"], "FAIL")
        self.assertEqual(evaluate_capacity_window(window(avg_tpot_ms=12),
                                                  plan=PLAN, watermark=WATERMARK)["status"], "PASS")

    def test_window_invalid_and_failure_are_distinct(self):
        cases = {
            "evidence_valid": "INVALID", "sent_qps": "INVALID",
            "p95_send_lag_ms": "INVALID", "p50_ttft_ms": "FAIL",
            "completed_qps": "FAIL", "release_span_s": "FAIL",
            "queue_growth_rps": "FAIL", "ttft_growth_ms": "FAIL",
            "contract_ok": "FAIL", "failed": "FAIL",
        }
        for key, expected in cases.items():
            w = window()
            if key == "evidence_valid":
                w[key] = False
            elif key == "sent_qps":
                w[key] = 0.06
            elif key == "p95_send_lag_ms":
                w[key] = 51
            elif key == "p50_ttft_ms":
                w[key] = 421
            elif key == "completed_qps":
                w[key] = 0.04
            elif key == "release_span_s":
                w[key] = 119
            elif key == "queue_growth_rps":
                w[key] = 0.02
            elif key == "ttft_growth_ms":
                w[key] = 51
            elif key == "contract_ok":
                w[key] = False
            elif key == "failed":
                w[key] = 1
                w["succeeded"] = 7
            with self.subTest(key=key):
                self.assertEqual(evaluate_capacity_window(w, plan=PLAN, watermark=WATERMARK)["status"], expected)
        self.assertEqual(evaluate_capacity_window(window(p50_ttft_ms=None),
                                                  plan=PLAN, watermark=WATERMARK)["status"], "INVALID")

    def test_two_independent_windows_are_required(self):
        one = confirm_capacity_point([window()], plan=PLAN, watermark=WATERMARK)
        self.assertEqual(one["status"], "INVALID")
        good = confirm_capacity_point([window("w1", "s1"), window("w2", "s2")],
                                      plan=PLAN, watermark=WATERMARK)
        self.assertEqual(good["status"], "PASS")
        self.assertEqual(good["completed_qps"], 0.05)
        dup = confirm_capacity_point([window("w1", "s1"), window("w1", "s1")],
                                     plan=PLAN, watermark=WATERMARK)
        self.assertEqual(dup["status"], "INVALID")
        mixed = confirm_capacity_point([window("w1", "s1", p50_ttft_ms=421), window("w2", "s2")],
                                       plan=PLAN, watermark=WATERMARK)
        self.assertEqual(mixed["status"], "FAIL")

    def test_next_probe_and_boundaries(self):
        self.assertEqual(next_capacity_probe(PLAN, [])["next_q"], 0.05)
        obs = [{"target_qps": 0.05, "status": "PASS"}]
        self.assertEqual(next_capacity_probe(PLAN, obs)["next_q"], 0.06)
        bracket = obs + [{"target_qps": 0.08, "status": "FAIL"}]
        self.assertAlmostEqual(next_capacity_probe(PLAN, bracket)["next_q"], 0.065)
        top = obs + [{"target_qps": 0.10, "status": "PASS"}]
        self.assertEqual(next_capacity_probe(PLAN, top)["state"], "lower_bound_only")
        low = [{"target_qps": 0.02, "status": "FAIL"}]
        self.assertEqual(next_capacity_probe(PLAN, low)["state"], "no_feasible_point")

    def test_capacity_report_keeps_three_rates_distinct(self):
        confirmed = [{"target_qps": 0.05, "completed_qps": 0.049},
                     {"target_qps": 0.08, "completed_qps": 0.076}]
        report = build_capacity_report(PLAN, confirmed=confirmed, failed_qps=[0.09],
                                        holdout={"eligible": True, "completed_qps": 0.078})
        self.assertEqual(report["status"], "confirmed")
        self.assertEqual(report["highest_passed_q"], 0.08)
        self.assertEqual(report["best_stable_completed_qps"], 0.076)
        self.assertEqual(report["delivered_qps"], 0.078)
        self.assertEqual(report["verified_failure_q"], 0.09)
        top = build_capacity_report(PLAN, confirmed=[{"target_qps": 0.10, "completed_qps": 0.095}])
        self.assertEqual(top["status"], "lower_bound_only")
        none = build_capacity_report(PLAN, failed_qps=[0.02])
        self.assertEqual(none["status"], "no_feasible_point")


if __name__ == "__main__":
    unittest.main()
