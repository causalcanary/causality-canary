"""Command-line interface for causality-canary."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import pathlib
import random
import sys
from typing import Any, Callable, List

from .canary import CanaryReport, run_canary


def _synthetic_ohlcv(n: int = 120, seed: int = 7) -> List[dict]:
    rng = random.Random(seed)
    price = 100.0
    rows = []
    for i in range(n):
        ret = rng.gauss(0.0004, 0.014)
        open_p = price
        close_p = max(1.0, open_p * (1.0 + ret))
        high_p = max(open_p, close_p) * (1.0 + abs(rng.gauss(0.0, 0.004)))
        low_p = min(open_p, close_p) * (1.0 - abs(rng.gauss(0.0, 0.004)))
        vol = int(1_000_000 * (1.0 + rng.uniform(-0.3, 0.6)))
        rows.append(
            {
                "bar": i,
                "open": round(open_p, 4),
                "high": round(high_p, 4),
                "low": round(low_p, 4),
                "close": round(close_p, 4),
                "volume": vol,
            }
        )
        price = close_p
    return rows


def _demo_clean_causal_sma(rows: List[dict]) -> List[float]:
    closes = [r["close"] for r in rows]
    out = []
    for i in range(len(closes)):
        w = closes[max(0, i - 4) : i + 1]
        out.append(sum(w) / len(w))
    return out


def _demo_leaking_shift_minus_one(rows: List[dict]) -> List[float]:
    closes = [r["close"] for r in rows]
    out = []
    for i in range(len(closes)):
        nxt = closes[i + 1] if i + 1 < len(closes) else closes[i]
        out.append((nxt - closes[i]) / closes[i])
    return out


def _demo_leaking_full_frame_zscore(rows: List[dict]) -> List[float]:
    closes = [r["close"] for r in rows]
    mean = sum(closes) / len(closes)
    var = sum((x - mean) ** 2 for x in closes) / len(closes)
    std = math.sqrt(var) or 1.0
    return [(x - mean) / std for x in closes]


def _load_target(spec: str) -> Callable[[Any], Any]:
    if ":" not in spec:
        raise SystemExit("Target must be formatted as path/to/file.py:function_name")
    file_part, func_name = spec.rsplit(":", 1)
    path = pathlib.Path(file_part).resolve()
    if not path.exists():
        raise SystemExit(f"Target file not found: {path}")
    mod_spec = importlib.util.spec_from_file_location("user_signal_module", str(path))
    if mod_spec is None or mod_spec.loader is None:
        raise SystemExit(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)
    fn = getattr(module, func_name, None)
    if not callable(fn):
        raise SystemExit(f"Callable {func_name!r} not found in {path}")
    return fn


def _load_csv(csv_path: str, as_pandas: bool) -> Any:
    if as_pandas:
        import pandas as pd  # type: ignore

        return pd.read_csv(csv_path)
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            parsed = {}
            for k, v in row.items():
                try:
                    parsed[k] = float(v)
                except (TypeError, ValueError):
                    parsed[k] = v
            rows.append(parsed)
    return rows


def _print_report(label: str, report: CanaryReport, as_json: bool) -> None:
    if as_json:
        payload = report.to_dict()
        payload["target"] = label
        print(json.dumps(payload, indent=2))
        return
    status = "PASS" if report.passed else "FAIL (LOOKAHEAD LEAK DETECTED)"
    print(f"[{status}] {label}  (bars={report.total_bars}, cuts={report.cut_points})")
    for f in report.findings:
        print(f"  - {f.check}: {f.message}")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="causality-canary",
        description="Detect lookahead and future-data leakage in Python time-series pipelines.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run a 3-case demo (1 clean, 2 leaking signals).")
    p_demo.add_argument("--json", action="store_true", help="Emit JSON summary.")

    p_check = sub.add_parser("check", help="Run causality checks on path/to/file.py:func.")
    p_check.add_argument("target", help="Target callable as file.py:func_name")
    p_check.add_argument("--csv", help="Optional CSV input file (defaults to synthetic OHLCV).")
    p_check.add_argument("--pandas", action="store_true", help="Pass input as a pandas.DataFrame.")
    p_check.add_argument("--cuts", help="Comma-separated bar cut points, e.g. 30,60,90.")
    p_check.add_argument("--atol", type=float, default=1e-9, help="Absolute numeric tolerance.")
    p_check.add_argument("--rtol", type=float, default=1e-9, help="Relative numeric tolerance.")
    p_check.add_argument("--json", action="store_true", help="Emit JSON report.")

    args = parser.parse_args(argv)

    if args.command == "demo":
        data = _synthetic_ohlcv(120)
        cases = [
            ("clean_causal_sma5", _demo_clean_causal_sma),
            ("leaky_shift_minus_one", _demo_leaking_shift_minus_one),
            ("leaky_full_frame_zscore", _demo_leaking_full_frame_zscore),
        ]
        results = []
        for label, fn in cases:
            rep = run_canary(fn, data)
            results.append((label, rep))
            if not args.json:
                _print_report(label, rep, as_json=False)
        if args.json:
            print(json.dumps([{**r.to_dict(), "target": lbl} for lbl, r in results], indent=2))
        return 0

    fn = _load_target(args.target)
    if args.csv:
        data = _load_csv(args.csv, as_pandas=args.pandas)
    else:
        data = _synthetic_ohlcv(120)
        if args.pandas:
            import pandas as pd  # type: ignore

            data = pd.DataFrame(data)
    cuts = [int(x.strip()) for x in args.cuts.split(",") if x.strip()] if args.cuts else None
    rep = run_canary(fn, data, cut_points=cuts, atol=args.atol, rtol=args.rtol)
    _print_report(args.target, rep, as_json=args.json)
    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
