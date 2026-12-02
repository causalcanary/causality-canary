"""Cross-module, library-style scaler used by Teardown #3.

Computes a full-series z-score on whatever series it is given. The future-peeking
aggregate lives here, behind a helper/library call, not as an inline ``.mean()`` /
``.std()`` in the signal function. Synthetic demo only; zero external data.
"""
from __future__ import annotations

import pandas as pd


def library_style_zscore(values: pd.Series) -> pd.Series:
    """Fit/transform on the entire incoming series (full-history mean and std)."""
    mu = values.mean()
    sd = values.std(ddof=0)
    return (values - mu) / sd
