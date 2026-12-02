import math
import unittest

from causality_canary import run_canary
from causality_canary.cli import (
    _demo_clean_causal_sma,
    _demo_leaking_full_frame_zscore,
    _demo_leaking_shift_minus_one,
    _synthetic_ohlcv,
    main,
)


class TestCausalityCanary(unittest.TestCase):
    def setUp(self) -> None:
        self.data = _synthetic_ohlcv(80, seed=11)

    def test_clean_causal_signal_passes(self) -> None:
        report = run_canary(_demo_clean_causal_sma, self.data)
        self.assertTrue(report.passed)
        self.assertEqual(report.findings, [])

    def test_shift_minus_one_fails_prefix_and_perturbation(self) -> None:
        report = run_canary(_demo_leaking_shift_minus_one, self.data, cut_points=[30, 50])
        self.assertFalse(report.passed)
        checks = {f.check for f in report.findings}
        self.assertIn("prefix_invariance", checks)
        self.assertIn("future_perturbation", checks)
        # First leaking bar for cut=30 under shift(-1) is bar 29.
        bar_indices = {f.bar_index for f in report.findings if f.cut_point == 30}
        self.assertIn(29, bar_indices)

    def test_full_frame_zscore_fails_both_checks(self) -> None:
        report = run_canary(_demo_leaking_full_frame_zscore, self.data, cut_points=[30, 50])
        self.assertFalse(report.passed)
        checks = {f.check for f in report.findings}
        self.assertEqual(checks, {"prefix_invariance", "future_perturbation"})
        # Full-frame mean/std leaks all the way back to bar 0.
        self.assertTrue(any(f.bar_index == 0 for f in report.findings))

    def test_centered_rolling_window_fails(self) -> None:
        def centered_mean(rows):
            closes = [r["close"] for r in rows]
            out = []
            for i in range(len(closes)):
                lo = max(0, i - 1)
                hi = min(len(closes), i + 2)
                out.append(sum(closes[lo:hi]) / (hi - lo))
            return out

        report = run_canary(centered_mean, self.data, cut_points=[25, 50])
        self.assertFalse(report.passed)
        self.assertTrue(any(f.bar_index == 24 for f in report.findings))

    def test_cli_demo_exits_zero(self) -> None:
        rc = main(["demo"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
