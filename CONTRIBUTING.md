# Contributing

Thank you for helping improve Causal Canary.

## Setup

Python 3.9+ is required. The core library and CLI use the standard library only.

```bash
# optional: isolate the workspace
python3 -m venv .venv
source .venv/bin/activate

# optional extras for --pandas and the Teardown #3 demo
python3 -m pip install -e ".[pandas]"
```

## Tests

Please run the unit suite and the Teardown #3 demo before opening a pull request. Use `python3 -B` and `PYTHONDONTWRITEBYTECODE=1` so the tree stays free of `.pyc` files:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -B -m unittest tests.test_canary -v
PYTHONDONTWRITEBYTECODE=1 python3 -B demo_teardown_03.py
```

The unit suite should report `OK` (5 tests). The Teardown #3 demo should report `leaky_signal` as `FAIL (LOOKAHEAD LEAK DETECTED)` with `violations=4/25` and `causal_signal` as `PASS` with `violations=0/25`, `max_abs_diff=0.000000`.

## Pull requests

- Keep the core library zero-dependency.
- Do not add statistical overfitting scores, Sharpe-haircut calculators, or trading-advice features.
- Prefer a failing test that reproduces a causality fault, then the fix.
- Do not commit secrets, personal contact details, or `.pyc` / `__pycache__` files.
- If you change a documented numeric result, update the README and the matching teardown write-up in the same pull request, and paste the fresh command output.

## Code of conduct

Be precise, be kind, and assume good faith. This is a small toolkit for catching runtime leaks, not a trading desk.
