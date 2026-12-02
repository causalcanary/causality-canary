#!/usr/bin/env python3
"""
Causal Canary — Teardown #3 Runnable Synthetic Demo
Bug class: Helper-function, cross-module, and library dataflow leakage
(runtime execution-path lookahead that static/AST linters document they cannot trace)

Free static linters such as MIT leakguard-mcp already document that they flag obvious
inline full-series z-score / scaler leakage (rules LG003 / LG006). This demo does not
claim that inline pattern as a unique wedge. It hides the same full-series aggregate
behind a cross-module helper (demo_teardown_03_lib.library_style_zscore), which is
the class of leak those linters say they miss: values flowing through function calls,
no cross-module taint, and no runtime execution.

Zero external data, zero proprietary logic. Uses a seeded 600-bar synthetic OHLCV series
with a regime volatility shift at bar 350. Truncated-prefix replay treats the signal as
a black box and catches the hidden full-series z-score in <1 second.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Cross-module helper (same directory). Keep the import local so the leak is not
# an inline .mean()/.std() in leaky_signal.
import demo_teardown_03_lib


def make_synthetic_bars(n: int = 600, seed: int = 42) -> pd.DataFrame:
    """Pure synthetic random walk with a volatility regime shift at bar 350."""
    rng = np.random.default_rng(seed)
    rets = np.empty(n, dtype=float)
    # Regime 1 (bars 0..349): calm drift
    rets[:350] = rng.normal(loc=0.0002, scale=0.006, size=350)
    # Regime 2 (bars 350..599): high-volatility crash & rebound
    rets[350:430] = rng.normal(loc=-0.0045, scale=0.022, size=80)
    rets[430:] = rng.normal(loc=0.0018, scale=0.015, size=n - 430)

    close = 100.0 * np.exp(np.cumsum(rets))
    dates = pd.bdate_range("2024-01-02", periods=n)
    return pd.DataFrame({"date": dates, "close": close})


# ---------------------------------------------------------------------------
# 1. LEAKY SIGNAL
# The full-series mean/std is NOT written inline here. It lives in a helper
# module (demo_teardown_03_lib). Inline forms of this math are already in
# scope for static rules such as leakguard-mcp LG003/LG006; this demo is
# about the helper/library dataflow case those rules document they cannot follow.
# ---------------------------------------------------------------------------
def leaky_signal(df: pd.DataFrame) -> pd.Series:
    """10-bar return z-score via a cross-module full-series scaler helper."""
    ret10 = df["close"].pct_change(10)
    z_full = demo_teardown_03_lib.library_style_zscore(ret10)
    # Mean-reversion position: long when z < -1.0, flat otherwise
    pos = (z_full < -1.0).astype(float)
    return pos


# ---------------------------------------------------------------------------
# 2. CAUSAL FIX (strictly backward-looking rolling/expanding stats)
# ---------------------------------------------------------------------------
def causal_signal(df: pd.DataFrame, window: int = 60) -> pd.Series:
    """Same 10-bar return z-score, strictly using rolling trailing window."""
    ret10 = df["close"].pct_change(10)
    mu = ret10.rolling(window, min_periods=window).mean()
    sd = ret10.rolling(window, min_periods=window).std(ddof=0)
    z_causal = (ret10 - mu) / sd.replace(0.0, np.nan)
    pos = (z_causal < -1.0).astype(float)
    return pos


# ---------------------------------------------------------------------------
# 3. RUNTIME CANARY: Truncated-prefix replay (t vs t+k)
# ---------------------------------------------------------------------------
def run_prefix_canary(
    df: pd.DataFrame,
    signal_fn,
    checkpoints: list[int],
    atol: float = 1e-12,
) -> dict:
    """
    Replays signal_fn on truncated prefixes df.iloc[:t+1] and compares the signal
    at bar t against the signal at bar t computed on the full dataframe.
    Any mismatch proves future bars (t+1..N) leaked backward into bar t.
    """
    full_sig = signal_fn(df)
    violations = []
    max_abs_diff = 0.0

    for t in checkpoints:
        prefix_sig = signal_fn(df.iloc[: t + 1].copy())
        val_prefix = float(prefix_sig.iloc[t])
        val_full = float(full_sig.iloc[t])
        diff = abs(val_prefix - val_full)
        if not (math.isnan(val_prefix) and math.isnan(val_full)):
            if math.isnan(diff) or diff > max_abs_diff:
                max_abs_diff = diff
            if math.isnan(diff) or diff > atol:
                violations.append(
                    {
                        "bar_idx": t,
                        "date": str(df["date"].iloc[t].date()),
                        "prefix_val": val_prefix,
                        "full_val": val_full,
                        "abs_diff": diff,
                    }
                )

    return {
        "passed": len(violations) == 0,
        "checked": len(checkpoints),
        "violations": violations,
        "max_abs_diff": max_abs_diff,
    }


def quick_eval(df: pd.DataFrame, signal_fn) -> tuple[float, int]:
    """Toy next-bar return Sharpe (annualized) and trade flips on synthetic fixture."""
    pos = signal_fn(df).shift(1).fillna(0.0)
    next_ret = df["close"].pct_change().fillna(0.0)
    strat = pos * next_ret
    sd = strat.std(ddof=0)
    sharpe = (strat.mean() / sd * math.sqrt(252)) if sd > 0 else 0.0
    entries = int(((pos.diff().fillna(0.0)) > 0).sum())
    return float(sharpe), entries


def main() -> int:
    df = make_synthetic_bars(n=600, seed=42)
    checkpoints = list(range(80, 580, 20))

    print("=== Causal Canary Demo — Teardown #3 (Helper / Library Dataflow Leakage) ===")
    print(f"Fixture: {len(df)} synthetic bars (seed=42, regime shift @ bar 350)")
    print(f"Checkpoints tested: {len(checkpoints)} prefix truncations (bars 80..560 step 20)\n")

    for label, fn in [("leaky_signal", leaky_signal), ("causal_signal", causal_signal)]:
        res = run_prefix_canary(df, fn, checkpoints)
        sharpe, entries = quick_eval(df, fn)
        status = "PASS" if res["passed"] else "FAIL (LOOKAHEAD LEAK DETECTED)"
        print(f"[{label}] status={status}")
        print(f"  violations={len(res['violations'])}/{res['checked']}  max_abs_diff={res['max_abs_diff']:.6f}")
        print(f"  synthetic_sharpe={sharpe:+.2f}  entries={entries}")
        if res["violations"]:
            first = res["violations"][0]
            print(
                f"  first_leak: bar={first['bar_idx']} ({first['date']}) "
                f"prefix_val={first['prefix_val']:.4f} vs full_val={first['full_val']:.4f} "
                f"(diff={first['abs_diff']:.4f})"
            )
            sample = ", ".join(str(v["bar_idx"]) for v in res["violations"][:5])
            print(f"  leaking_bars (first 5): [{sample}]")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
