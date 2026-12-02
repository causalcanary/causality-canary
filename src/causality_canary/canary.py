"""Core lookahead and future-data leakage checks."""

from __future__ import annotations

import copy
import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable, List, Optional, Sequence


@dataclass
class LeakFinding:
    check: str
    cut_point: int
    bar_index: int
    full_value: Any
    test_value: Any
    abs_diff: Optional[float] = None
    message: str = ""


@dataclass
class CanaryReport:
    passed: bool
    checks_run: List[str] = field(default_factory=list)
    cut_points: List[int] = field(default_factory=list)
    findings: List[LeakFinding] = field(default_factory=list)
    total_bars: int = 0

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "checks_run": self.checks_run,
            "cut_points": self.cut_points,
            "total_bars": self.total_bars,
            "findings": [asdict(f) for f in self.findings],
        }


def _is_pandas_frame(obj: Any) -> bool:
    return type(obj).__module__.startswith("pandas") and hasattr(obj, "iloc")


def _to_sequence(output: Any) -> List[Any]:
    if _is_pandas_frame(output):
        if hasattr(output, "to_numpy"):
            arr = output.to_numpy()
            return arr.tolist()
    if hasattr(output, "tolist"):
        return list(output.tolist())
    return list(output)


def _slice_prefix(data: Any, cut: int) -> Any:
    if _is_pandas_frame(data):
        return data.iloc[:cut].copy()
    if hasattr(data, "copy"):
        return data[:cut].copy()
    return copy.deepcopy(data[:cut])


def _perturb_future(data: Any, cut: int, seed: int) -> Any:
    rng = random.Random(seed + cut)
    if _is_pandas_frame(data):
        out = data.copy(deep=True)
        n_rows = len(out)
        if hasattr(out, "columns"):
            for col in out.columns:
                if str(out[col].dtype).startswith(("float", "int")):
                    col_vals = out[col].tolist()
                    for idx in range(cut, n_rows):
                        v = col_vals[idx]
                        if v is not None and not (isinstance(v, float) and math.isnan(v)):
                            mult = 1.0 + rng.uniform(0.35, 1.25) * rng.choice([-1.0, 1.0])
                            col_vals[idx] = float(v) * mult + rng.uniform(1.0, 10.0)
                    out[col] = col_vals
        else:
            vals = out.tolist()
            for idx in range(cut, n_rows):
                v = vals[idx]
                if v is not None and not (isinstance(v, float) and math.isnan(v)):
                    mult = 1.0 + rng.uniform(0.35, 1.25) * rng.choice([-1.0, 1.0])
                    vals[idx] = float(v) * mult + rng.uniform(1.0, 10.0)
            out.iloc[:] = vals
        return out

    out = copy.deepcopy(data)
    for idx in range(cut, len(out)):
        row = out[idx]
        if isinstance(row, dict):
            for k, v in list(row.items()):
                if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(float(v)):
                    mult = 1.0 + rng.uniform(0.35, 1.25) * rng.choice([-1.0, 1.0])
                    row[k] = float(v) * mult + rng.uniform(1.0, 10.0)
        elif isinstance(row, (int, float)) and not isinstance(row, bool) and not math.isnan(float(row)):
            mult = 1.0 + rng.uniform(0.35, 1.25) * rng.choice([-1.0, 1.0])
            out[idx] = float(row) * mult + rng.uniform(1.0, 10.0)
    return out


def _is_nan(val: Any) -> bool:
    try:
        return isinstance(val, float) and math.isnan(val)
    except Exception:
        return False


def _values_equal(a: Any, b: Any, atol: float, rtol: float) -> tuple[bool, Optional[float]]:
    if _is_nan(a) and _is_nan(b):
        return True, 0.0
    if _is_nan(a) or _is_nan(b):
        return False, None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        diff = abs(float(a) - float(b))
        ok = math.isclose(float(a), float(b), rel_tol=rtol, abs_tol=atol)
        return ok, diff
    return a == b, None


def _default_cut_points(n: int) -> List[int]:
    if n < 6:
        raise ValueError(f"Dataset too short for causality checks (need >= 6 bars, got {n}).")
    raw = [max(3, int(n * frac)) for frac in (0.35, 0.60, 0.85)]
    cuts = sorted({c for c in raw if 2 <= c < n})
    return cuts


def check_prefix_invariance(
    fn: Callable[[Any], Any],
    data: Any,
    cut_points: Optional[Sequence[int]] = None,
    atol: float = 1e-9,
    rtol: float = 1e-9,
) -> List[LeakFinding]:
    """Verify that fn(data[:k])[i] == fn(data)[i] for all i < k."""
    n = len(data)
    cuts = list(cut_points) if cut_points is not None else _default_cut_points(n)
    full_seq = _to_sequence(fn(data))
    findings: List[LeakFinding] = []
    for cut in cuts:
        if not (1 <= cut < n):
            continue
        pref_seq = _to_sequence(fn(_slice_prefix(data, cut)))
        limit = min(cut, len(pref_seq), len(full_seq))
        for idx in range(limit):
            ok, diff = _values_equal(full_seq[idx], pref_seq[idx], atol=atol, rtol=rtol)
            if not ok:
                findings.append(
                    LeakFinding(
                        check="prefix_invariance",
                        cut_point=cut,
                        bar_index=idx,
                        full_value=full_seq[idx],
                        test_value=pref_seq[idx],
                        abs_diff=diff,
                        message=(
                            f"Prefix truncation at bar {cut} changed output at bar {idx}: "
                            f"full={full_seq[idx]!r} vs prefix={pref_seq[idx]!r}"
                        ),
                    )
                )
                break
    return findings


def check_future_perturbation(
    fn: Callable[[Any], Any],
    data: Any,
    cut_points: Optional[Sequence[int]] = None,
    atol: float = 1e-9,
    rtol: float = 1e-9,
    seed: int = 42,
) -> List[LeakFinding]:
    """Verify that modifying rows >= k never alters outputs at bars < k."""
    n = len(data)
    cuts = list(cut_points) if cut_points is not None else _default_cut_points(n)
    full_seq = _to_sequence(fn(data))
    findings: List[LeakFinding] = []
    for cut in cuts:
        if not (1 <= cut < n):
            continue
        pert_seq = _to_sequence(fn(_perturb_future(data, cut, seed=seed)))
        limit = min(cut, len(pert_seq), len(full_seq))
        for idx in range(limit):
            ok, diff = _values_equal(full_seq[idx], pert_seq[idx], atol=atol, rtol=rtol)
            if not ok:
                findings.append(
                    LeakFinding(
                        check="future_perturbation",
                        cut_point=cut,
                        bar_index=idx,
                        full_value=full_seq[idx],
                        test_value=pert_seq[idx],
                        abs_diff=diff,
                        message=(
                            f"Perturbing future bars >= {cut} changed output at bar {idx}: "
                            f"full={full_seq[idx]!r} vs perturbed={pert_seq[idx]!r}"
                        ),
                    )
                )
                break
    return findings


def run_canary(
    fn: Callable[[Any], Any],
    data: Any,
    cut_points: Optional[Sequence[int]] = None,
    atol: float = 1e-9,
    rtol: float = 1e-9,
    seed: int = 42,
) -> CanaryReport:
    """Run both prefix-invariance and future-perturbation lookahead checks."""
    n = len(data)
    cuts = list(cut_points) if cut_points is not None else _default_cut_points(n)
    findings = []
    findings.extend(check_prefix_invariance(fn, data, cut_points=cuts, atol=atol, rtol=rtol))
    findings.extend(check_future_perturbation(fn, data, cut_points=cuts, atol=atol, rtol=rtol, seed=seed))
    return CanaryReport(
        passed=(len(findings) == 0),
        checks_run=["prefix_invariance", "future_perturbation"],
        cut_points=cuts,
        findings=findings,
        total_bars=n,
    )
