"""Offline checks for the StageReport capacity-candidate frontier."""

import unittest

from redrsi_serve.capacity_frontier import (
    build_capacity_frontier,
    candidate_from_attempt,
)
from redrsi_serve.run_spec import effective_slo_from_spec


SPEC = {
    "spec_version": "1.3",
    "slo": {"watermark": {"p50_ttft_ms": 5000, "avg_tpot_ms": 12}},
    "operating_point": {"client_concurrency": 2, "expected_serving_width": 16},
    "workload": {"isl": 3, "osl": 2048},
}
WATERMARK = effective_slo_from_spec(SPEC)


def candidate(candidate_id, drain_ms, ttft_ratio, tpot_ratio, **overrides):
    out = {
        "candidate_id": candidate_id, "slot": "candidate",
        "decision": "REJECT", "snapshot_ref": "git:" + candidate_id,
        "commit": candidate_id, "target_scope": "layer", "role": "schedule",
        "drain_ms": drain_ms, "p50_ttft_ms": ttft_ratio * 5000.0,
        "avg_tpot_ms": tpot_ratio * 12.0, "ttft_ratio": ttft_ratio,
        "tpot_ratio": tpot_ratio, "watermark_viol": max(ttft_ratio, tpot_ratio),
        "watermark_feasible": True, "quality_passed": True, "reproducible": True,
    }
    out.update(overrides)
    return out


class CapacityFrontierTests(unittest.TestCase):
    def test_keeps_entry_champion_and_two_nondominated_reserves(self):
        entry = candidate("entry", 100.0, 0.9, 0.9, slot="entry")
        champion = candidate("champion", 80.0, 0.98, 0.98, slot="champion")
        a = candidate("a", 100.0, 0.5, 0.55)
        b = candidate("b", 90.0, 0.7, 0.8)
        e = candidate("e", 120.0, 0.2, 0.4)
        dominated = candidate("dominated", 130.0, 0.95, 0.95)

        frontier = build_capacity_frontier(
            entry=entry, champion=champion, candidates=[a, b, e, dominated], reserve_slots=2)

        slots = [c["slot"] for c in frontier["candidates"]]
        self.assertEqual(slots[:2], ["entry", "champion"])
        self.assertEqual(slots.count("reserve"), 2)
        reserve_ids = [c["candidate_id"] for c in frontier["candidates"] if c["slot"] == "reserve"]
        self.assertEqual(reserve_ids, ["e", "a"])  # worst ratio, then drain
        self.assertNotIn("dominated", [c["candidate_id"] for c in frontier["candidates"]])

    def test_slots_are_bounded_and_flags_gate_measurement_candidates(self):
        entry = candidate("entry", 100.0, 0.9, 0.9, slot="entry")
        champion = candidate("champion", 80.0, 0.98, 0.98, slot="champion")
        good = candidate("good", 100.0, 0.5, 0.5)
        bad_flag = candidate("bad-flag", 110.0, 0.2, 0.2, watermark_feasible=False)
        bad_quality = candidate("bad-quality", 111.0, 0.2, 0.2, quality_passed=False)
        no_snapshot = candidate("no-snapshot", 112.0, 0.2, 0.2, reproducible=False)

        frontier = build_capacity_frontier(
            entry=entry, champion=champion,
            candidates=[good, bad_flag, bad_quality, no_snapshot], reserve_slots=1)
        self.assertEqual([c["candidate_id"] for c in frontier["candidates"] if c["slot"] == "reserve"],
                         ["good"])
        empty = build_capacity_frontier(entry=entry, champion=champion, candidates=[good], reserve_slots=0)
        self.assertEqual(empty["candidates"], [entry, champion])

    def test_equal_objective_vector_does_not_consume_a_slot(self):
        entry = candidate("entry", 100.0, 0.9, 0.9, slot="entry")
        champion = candidate("champion", 80.0, 0.98, 0.98, slot="champion")
        same_as_champion = candidate("same", 80.0, 0.98, 0.98)
        better_margin = candidate("margin", 120.0, 0.5, 0.5)
        frontier = build_capacity_frontier(
            entry=entry, champion=champion, candidates=[same_as_champion, better_margin], reserve_slots=2)
        self.assertEqual([c["candidate_id"] for c in frontier["candidates"] if c["slot"] == "reserve"],
                         ["margin"])

    def test_existing_g_and_eps_make_nondominance_noise_aware(self):
        drain_a = candidate("drain-a", 100.0, 0.5, 0.5)
        drain_b = candidate("drain-b", 101.0, 0.5, 0.5)
        exact = build_capacity_frontier(entry=None, champion=None, candidates=[drain_a, drain_b])
        self.assertEqual([c["candidate_id"] for c in exact["candidates"]], ["drain-a"])
        tolerant = build_capacity_frontier(
            entry=None, champion=None, candidates=[drain_a, drain_b],
            reserve_slots=2, g_pct=3.0, eps_pct=2.0)
        self.assertEqual({c["candidate_id"] for c in tolerant["candidates"]},
                         {"drain-a", "drain-b"})
        self.assertEqual(tolerant["noise_gates"],
                         {"drain_gain_pct": 3.0, "watermark_tolerance_pct": 2.0})

        ratio_a = candidate("ratio-a", 100.0, 0.500, 0.5)
        ratio_b = candidate("ratio-b", 100.0, 0.505, 0.5)
        exact_ratio = build_capacity_frontier(entry=None, champion=None, candidates=[ratio_a, ratio_b])
        self.assertEqual([c["candidate_id"] for c in exact_ratio["candidates"]], ["ratio-a"])
        tolerant_ratio = build_capacity_frontier(
            entry=None, champion=None, candidates=[ratio_a, ratio_b], eps_pct=2.0)
        self.assertEqual({c["candidate_id"] for c in tolerant_ratio["candidates"]},
                         {"ratio-a", "ratio-b"})

    def test_candidate_from_attempt_requires_complete_feasible_evidence(self):
        trial = {
            "trial_id": "trial-7", "candidate_id": "cand-7",
            "status": "MEASURED", "decision": "REJECT", "feasible": True,
            "evidence_valid": True, "quality_result": {"accuracy_ok": True},
            "drain_ms": 100.0, "p50_ttft_ms": 100.0, "avg_tpot_ms": 6.0,
        }
        attempt = {"seq_id": 7, "target_scope": "layer", "role": "schedule",
                   "git_commit": "abc123", "eval_telemetry": {"trial_record": trial,
                                                              "capacity_ref": "refs/orsi/explore/x"}}
        got = candidate_from_attempt(attempt, WATERMARK)
        self.assertEqual(got["snapshot_ref"], "refs/orsi/explore/x")
        self.assertTrue(got["watermark_feasible"])
        self.assertEqual(got["candidate_id"], "trial-7")

        for change in ({"status": "SCREENING"}, {"feasible": False}, {"evidence_valid": False},
                       {"quality_result": {"accuracy_ok": False}}):
            bad = {"seq_id": 7, "git_commit": "abc123",
                   "eval_telemetry": {"trial_record": dict(trial, **change)}}
            with self.subTest(change=change):
                self.assertIsNone(candidate_from_attempt(bad, WATERMARK))
        no_ref = {"seq_id": 7, "eval_telemetry": {"trial_record": trial}}
        self.assertIsNone(candidate_from_attempt(no_ref, WATERMARK))


if __name__ == "__main__":
    unittest.main()
