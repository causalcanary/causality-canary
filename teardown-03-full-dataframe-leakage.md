# Teardown #3: The Lookahead Bug Static Linters Cannot Follow — Helper-Function, Cross-Module, and Library Dataflow Leaks

**Brand:** Causal Canary (`causality-canary`)
**Category:** Runtime Leak & Workflow-Fault Forensics
**Demo script:** `demo_teardown_03.py` plus cross-module helper `demo_teardown_03_lib.py` (600-bar seeded synthetic fixture, `seed=42`, zero external data)

---

## 1. What Free Static Linters Already Catch — And What They Say They Miss

Most backtest audits start with obvious lookahead tokens: `.shift(-1)`, `.bfill()`, `rolling(..., center=True)`, or future-dated joins. Static AST linters catch those in milliseconds.

They also already catch the *obvious inline* full-dataframe z-score / scaler pattern. Free static tools such as MIT `leakguard-mcp` document this directly (README fetched 2026-12-02 from `https://github.com/doazvjettu/leakguard-mcp` / `https://raw.githubusercontent.com/doazvjettu/leakguard-mcp/main/README.md`):

- **LG003** flags global-fit scaling: `StandardScaler().fit(full_df)` and hand-rolled full-series mean/std before a split.
- **LG006** flags whole-history aggregates used as features, including `.mean()` over the full series.

The inline form below is therefore **not** a unique wedge, and this teardown does not claim it is invisible to "every static linter":

```python
def leaky_signal_inline(df: pd.DataFrame) -> pd.Series:
    ret10 = df["close"].pct_change(10)
    # This inline full-series mean/std is exactly the class of leak
    # LG003 / LG006 document that they already flag.
    z_full = (ret10 - ret10.mean()) / ret10.std(ddof=0)
    return (z_full < -1.0).astype(float)
```

Those same linters document their own limits (same README, 2026-12-02). This is the honest remaining wedge:

- **"All rules: values flowing through function calls, dicts, or non-constant variables — no cross-function dataflow."**
- **"Single-file only — no cross-module taint tracking."**
- **"No runtime execution — cannot catch patterns that only emerge at runtime."**

So the bug this teardown actually demonstrates is a **helper-function, cross-module, and third-party-library dataflow leak**: a future-peeking aggregate or transform computed on another execution path — inside a helper, another module, or a library-style scaler — which an AST scan of the signal function cannot follow.

```python
# demo_teardown_03_lib.py  (a separate module; stands in for a helper or library)
def library_style_zscore(values: pd.Series) -> pd.Series:
    mu = values.mean()
    sd = values.std(ddof=0)
    return (values - mu) / sd

# demo_teardown_03.py
def leaky_signal(df: pd.DataFrame) -> pd.Series:
    ret10 = df["close"].pct_change(10)
    # No inline .mean()/.std() here. The full-history fit is behind the call.
    z_full = library_style_zscore(ret10)
    return (z_full < -1.0).astype(float)
```

Notice what is **not** in the signal function itself:

- No negative `.shift(-k)`.
- No `.bfill()` or `center=True`.
- No future column name.
- No inline full-series `.mean()` / `.std()` for a same-file AST rule to hang on to.

The same class of leak hides behind `StandardScaler().fit_transform(...)` when the fit happens inside a helper or a third-party library, behind a shared `normalize()` utility imported from another file, or behind a dynamically composed transform. A static linter that does not trace cross-function or cross-module dataflow, and that does not execute the job, cannot see the future bars entering the helper.

This teardown stays inside the runtime / workflow-fault boundary: it is about whether bar *t* was computed only from what was knowable at *t*. It is not a statistical overfitting report, not a data-snooping score, and not a claim that one signal is a better trading strategy.

The third-party linters named above were **not executed** on this demo in this repository (`NOT VERIFIED`). The narrowing follows their published rule text and stated limitations.

---

## 2. The 30-Second Runtime Catch (`causality-canary` Truncated-Prefix Replay)

Instead of guessing from syntax, a **truncated-prefix replay** treats the signal function as a black box — including whatever helpers or libraries it calls:

1. Compute `full_sig = signal_fn(df)` on the entire series (`0..N`).
2. For each checkpoint bar `t`, truncate the input to `df.iloc[:t+1]` (only bars strictly knowable at time `t`) and compute `prefix_sig = signal_fn(df.iloc[:t+1])`.
3. Compare `prefix_sig.iloc[t]` against `full_sig.iloc[t]`.

If the signal is truly causal, the difference at every checkpoint `t` is **`0.000000`**. Any non-zero delta proves future bars (`t+1..N`) leaked backward into bar *t*, even when that leak was computed inside a helper or library.

### Verified Output (`python3 -B demo_teardown_03.py`)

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

**What just happened in under a second:**

- At **bar 100 (`2024-05-21`)**, the live-prefix signal fired **`1.0` (LONG)**, while the full-dataframe backtest quietly recorded **`0.0` (FLAT)** because the future regime shift at bar 350 widened the full-series denominator inside the helper (`values.std()`).
- Across the 600-bar fixture, the hidden full-dataframe scaling silently deleted nearly half the signal's entries (**`12` entries vs `21` causal entries**), changing which bars would have been treated as entries. That is a runtime causality fault: the value at bar *t* depended on bars after *t*.
- The `synthetic_sharpe` figures are a toy diagnostic printed by the demo script so a reader can see that the leaked and causal series are not the same computed object. They are **not** a strategy-quality claim, not an overfitting score, and not evidence of a tradable edge.

---

## 3. The 1-Line Causal Fix

Replace whole-series aggregates with strictly backward-looking rolling (or expanding) statistics — and fit any ML scaler strictly inside each walk-forward training fold, including when that fit lives in a helper or a library call:

```python
def causal_signal(df: pd.DataFrame, window: int = 60) -> pd.Series:
    ret10 = df["close"].pct_change(10)
    mu = ret10.rolling(window, min_periods=window).mean()
    sd = ret10.rolling(window, min_periods=window).std(ddof=0)
    z_causal = (ret10 - mu) / sd.replace(0.0, np.nan)
    return (z_causal < -1.0).astype(float)
```

Re-running the prefix canary immediately returns **`status=PASS` (`violations=0/25`, `max_abs_diff=0.000000`)**.

---

## 4. Run It Yourself — Or Inquire About a Forensic Leak Audit

- **Free MIT CLI (`causality-canary`):** Drop truncated-prefix replay directly into your local test suite (this repository).
- **Flat-Fee Workflow & Backtest Leak Audit (`Causal Canary`):** Want a clean PASS/FAIL runtime leak, stale-input, and workflow-fault audit on your own Python pipeline before deploying capital or shipping to clients? Inquire at `causalcanary@proton.me`. This is an inquiry, not a booking and not a deposit. Rungs are `$195` / `$249–$309` / `$499` flat, with scope agreed in writing before work starts.
