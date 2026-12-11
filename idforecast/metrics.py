"""Scale-free error measures for intermittent-demand forecasts.

Same formulas as in the notebook (Hyndman & Koehler 2006 for the scaling by the
naive one-step error; Doszyn 2019 for sME). ``y_train`` is the training part of
the series, ``y_test`` the actual values of the forecast horizon, ``y_pred`` the
forecasts. A value below 1 beats the in-sample naive forecast (RMSSE, AMSE).
"""
from __future__ import annotations

import numpy as np


def _arrays(y_train, y_test, y_pred):
    return (np.asarray(y_train, dtype=float), np.asarray(y_test, dtype=float),
            np.asarray(y_pred, dtype=float))


def rmsse(y_train, y_test, y_pred) -> float:
    """Root mean squared scaled error: forecast MSE over the in-sample naive one-step MSE."""
    y_train, y_test, y_pred = _arrays(y_train, y_test, y_pred)
    top = np.mean((y_test - y_pred) ** 2)
    bottom = np.mean(np.diff(y_train) ** 2)
    return float(np.sqrt(top / bottom))


def amse(y_train, y_test, y_pred) -> float:
    """Absolute mean scaled error as in the notebook: |sum of errors| over the horizon,
    divided by the horizon length and by the in-sample mean absolute naive error.
    Positive and negative errors cancel inside the sum, so it measures bias in size, not spread."""
    y_train, y_test, y_pred = _arrays(y_train, y_test, y_pred)
    top = abs(np.sum(y_test - y_pred))
    bottom = np.mean(np.abs(np.diff(y_train)))
    return float(top / bottom / len(y_pred))


def sme(y_train, y_test, y_pred) -> float:
    """Scaled mean error: mean forecast error divided by the mean of the training series.
    Positive = under-forecast, negative = over-forecast."""
    y_train, y_test, y_pred = _arrays(y_train, y_test, y_pred)
    return float(np.mean(y_test - y_pred) / np.mean(y_train))


def adi(y) -> float:
    """Average demand interval: number of periods divided by number of non-zero periods."""
    y = np.asarray(y, dtype=float)
    return float(len(y) / np.count_nonzero(y))


def cv2(y) -> float:
    """Squared coefficient of variation of the non-zero demand sizes."""
    nz = np.asarray(y, dtype=float)
    nz = nz[nz != 0]
    return float((np.std(nz) / np.mean(nz)) ** 2)


def classify(y, adi_cut: float = 4 / 3, cv2_cut: float = 0.49) -> str:
    """Syntetos-Boylan demand categories: smooth, erratic, intermittent, lumpy."""
    a, c = adi(y), cv2(y)
    if a < adi_cut:
        return "smooth" if c < cv2_cut else "erratic"
    return "intermittent" if c < cv2_cut else "lumpy"
