# Causal Canary (`causality-canary`)

Zero-dependency Python CLI and library that catches **lookahead bias and future-data leakage** in time-series, feature, and backtest pipelines before they ship.

Free static/AST linters already catch many obvious leaks. MIT [`leakguard-mcp`](https://github.com/doazvjettu/leakguard-mcp) documents that **LG003** (global-fit scaling / hand-rolled full-series mean-std) and **LG006** (whole-history aggregates such as `.mean()`) flag the *inline* full-dataframe z-score pattern `(x - x.mean()) / x.std()`. This project does **not** claim that inline pattern as a unique wedge.

The remaining, honest wedge is a **helper-function, cross-module, and third-party library dataflow leak**: a future-peeking aggregate or transform computed on another execution path — inside a helper, another module, or a library-style scaler — which an AST scan of the signal function cannot follow. Those same linters document that they do not trace values through function calls, do not track taint across modules, and do not execute the job. Causal Canary does: it treats the signal function as a black box and replays it at runtime.

Scope is **runtime and workflow causality only**. This toolkit does not produce statistical overfitting reports (DSR, CSCV, PBO, Sharpe-haircut calculators, or "is this edge real?" scores), trading advice, or strategy-alpha claims.

## What it catches

1. **Prefix-Truncation Leakage (`prefix_invariance`):** Re-runs your signal function on truncated prefixes `data[:k]` and verifies `fn(data[:k])[i] == fn(data)[i]` for every `i < k`. Catches `shift(-1)`, forward fills, and centered rolling windows.
2. **Future-Perturbation Leakage (`future_perturbation`):** Perturbs only future rows `>= k` (keeping dataset length constant) and verifies no output at any bar `< k` moves. Catches full-dataframe normalization, global scalers, and length-invariant leaks — including when that math is hidden behind a helper or library call.

## 30-Second Quickstart

The core CLI needs only the Python 3 standard library:

```bash
PYTHONPATH=src python3 -m causality_canary.cli demo
```

Verified output (`python3 -B`, this repository):

```text
[PASS] clean_causal_sma5  (bars=120, cuts=[42, 72, 102])
[FAIL (LOOKAHEAD LEAK DETECTED)] leaky_shift_minus_one  (bars=120, cuts=[42, 72, 102])
  - prefix_invariance: Prefix truncation at bar 42 changed output at bar 41: ...
  - future_perturbation: Perturbing future bars >= 42 changed output at bar 41: ...
[FAIL (LOOKAHEAD LEAK DETECTED)] leaky_full_frame_zscore  (bars=120, cuts=[42, 72, 102])
  - prefix_invariance: Prefix truncation at bar 42 changed output at bar 0: ...
  - future_perturbation: Perturbing future bars >= 42 changed output at bar 0: ...
```

## Check Your Own Signal Function (CI-Ready)

```bash
PYTHONPATH=src python3 -m causality_canary.cli check path/to/signals.py:compute_signal --csv prices.csv --pandas
```

Exits `0` on `PASS` and `1` on any detected leak (supports `--json` for CI artifacts). The `--pandas` flag and Teardown #3 demo require the optional `pandas` extra (`pandas` + `numpy`).

## Python API

```python
from causality_canary import run_canary

report = run_canary(my_signal_fn, df)
assert report.passed, report.findings
```

## Three teardowns

All three use seeded synthetic fixtures only (zero external or proprietary data). Teardowns #1 and #2 are leaks that static linters often already flag; they are included so you can see the runtime canary confirm them. Teardown #3 is the helper / cross-module / library dataflow case those linters say they cannot follow.

### Teardown #1 — Next-bar `shift(-1)` leak

A signal that peeks at `closes[i+1]` when computing bar `i`. Static linters commonly flag this token. The runtime canary confirms it: prefix truncation at bar 42 changes the output at bar 41, and perturbing future bars does the same. Built-in demo target: `leaky_shift_minus_one`. See the Quickstart output above.

### Teardown #2 — Inline full-dataframe z-score

```python
z = (ret10 - ret10.mean()) / ret10.std()
```

This *inline* full-series aggregate is exactly the class of leak MIT `leakguard-mcp` rules **LG003** and **LG006** document that they already flag. Causal Canary still catches it at runtime (the leak reaches bar 0 on every cut), but this is **not** a unique wedge. Built-in demo target: `leaky_full_frame_zscore`.

### Teardown #3 — Helper-function, cross-module, and library dataflow leak

The same full-series z-score is moved behind a helper in a second module (`demo_teardown_03_lib.library_style_zscore`). The signal function itself has no inline `.mean()` / `.std()`, no `shift(-1)`, no `center=True`. A linter that does not trace cross-module dataflow and does not execute the job cannot follow the future bars into the helper. Truncated-prefix replay can.

Requires optional `pandas` + `numpy`:

```bash
python3 -B demo_teardown_03.py
```

Verified output (`python3 -B demo_teardown_03.py`):

```text
=== Causal Canary Demo — Teardown #3 (Helper / Library Dataflow Leakage) ===
Fixture: 600 synthetic bars (seed=42, regime shift @ bar 350)
Checkpoints tested: 25 prefix truncations (bars 80..560 step 20)

[leaky_signal] status=FAIL (LOOKAHEAD LEAK DETECTED)
  violations=4/25  max_abs_diff=1.000000
  synthetic_sharpe=-0.54  entries=12
  first_leak: bar=100 (2024-05-21) prefix_val=1.0000 vs full_val=0.0000 (diff=1.0000)
  leaking_bars (first 5): [100, 160, 240, 340]

[causal_signal] status=PASS
  violations=0/25  max_abs_diff=0.000000
  synthetic_sharpe=-0.55  entries=21
```

At bar 100 (`2024-05-21`), the live-prefix signal fired `1.0` (long) while the full-dataframe run recorded `0.0` (flat), because the future regime shift at bar 350 widened the helper's full-series standard deviation. The `synthetic_sharpe` figures are a toy diagnostic so a reader can see that the leaked and causal series are not the same computed object. They are **not** a strategy-quality claim, not an overfitting score, and not evidence of a tradable edge.

Full write-up: [`teardown-03-full-dataframe-leakage.md`](teardown-03-full-dataframe-leakage.md). The 1-line fix is a strictly backward-looking rolling (or expanding) statistic, with any scaler fit confined to each walk-forward training fold — including when that fit lives in a helper or library call.

The third-party linters named above were **not executed** on these demos in this repository (`NOT VERIFIED`). The narrowing follows their published rule text and stated limitations.

## Pro waitlist (honest, no checkout)

A tighter, CI-ready ruleset and planted-fault regression fixtures are planned as a paid Pro add-on. There is **no Pro price in this README** and **no checkout**. Joining the waitlist is not a purchase and does not reserve a license. If you want to be told when that ruleset opens, email **`causalcanary@proton.me`**.

## Flat-fee runtime-leak and workflow-forensics audits

If you already have a scar and want a written PASS/FAIL fault receipt on *your* pipeline, these are the transparent flat-fee rungs (scope agreed in writing before work starts; no payment is collected from a README inquiry):

| Rung | Flat fee | What you get |
|---|---|---|
| Single-Pipeline Triage | `$195` | A focused runtime-causality and workflow-fault audit of **one** backtest script or pipeline, with line-level reproduction steps for every confirmed fault. |
| Full Backtest & Data-Flow Forensics | `$249–$309` | Priced by repo size and data-source count (quoted before work starts, still inside this band). End-to-end ingestion, bar alignment, corporate-action / split / survivorship handling, forward-fill and silent NaN propagation, execution / fill / slippage / fee assumptions, CI / backtest reproducibility, plus a planted-fault regression harness you can keep running. |
| Deep Multi-Strategy Workflow Audit | `$499` | The same runtime-causality and workflow-fault scope across multi-file research and execution workflows, leak-regression CI setup, and a written remediation checklist. |

Inquire at **`causalcanary@proton.me`**. This is an inquiry, not a booking and not a deposit. Demand for these rungs is unproven.

## What we do not do

- Statistical overfitting report cards (DSR, CSCV, PBO, or similar)
- Sharpe-haircut calculators or "is this edge real?" second opinions
- Trading advice, signals, or strategy-alpha promises
- A guarantee that a strategy will make money live

If you need to know whether bar *t* was computed only from what was knowable at *t*, this is the right tool.

## Development

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -B -m unittest tests.test_canary -v
PYTHONDONTWRITEBYTECODE=1 python3 -B demo_teardown_03.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

MIT. Copyright (c) 2026 Causal Canary Contributors. See [LICENSE](LICENSE).
