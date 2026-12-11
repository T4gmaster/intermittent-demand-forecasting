import json
from pathlib import Path

import numpy as np
import pytest

from idforecast import adi, amse, classify, cv2, rmsse, sme

NOTEBOOK = Path(__file__).parent.parent / "notebooks" / "01_intermittent_demand_models.ipynb"


def test_hand_computed_values():
    y_train, y_test, y_pred = [2, 4, 6, 8], [10, 12], [9, 15]
    # naive one-step errors are all 2 -> MSE 4, MAE 2; forecast errors 1 and -3
    assert rmsse(y_train, y_test, y_pred) == pytest.approx(np.sqrt(((1 + 9) / 2) / 4))
    assert amse(y_train, y_test, y_pred) == pytest.approx(abs(1 - 3) / 2 / 2)
    assert sme(y_train, y_test, y_pred) == pytest.approx(((1 - 3) / 2) / 5)


def test_sme_sign_underforecast_positive():
    assert sme([5, 5, 5], [10], [4]) > 0 > sme([5, 5, 5], [10], [20])


def test_adi_cv2_classify():
    assert adi([0, 0, 3, 0, 5, 0]) == 3
    assert cv2([2, 2, 2]) == 0
    assert classify([1, 1, 1, 1]) == "smooth"
    assert classify([0, 0, 0, 2, 0, 0, 0, 2]) == "intermittent"
    assert classify([0, 0, 0, 1, 0, 0, 0, 20]) == "lumpy"


def test_matches_the_notebook_definitions():
    """The package must give the same numbers as the original notebook cell."""
    nb = json.loads(NOTEBOOK.read_text())
    cell = next("".join(c["source"]) for c in nb["cells"]
                if c["cell_type"] == "code" and "def rmsse" in "".join(c["source"]))
    ns = {"np": np}
    exec(cell, ns)
    rng = np.random.default_rng(0)
    for _ in range(20):
        y_train = rng.poisson(1.5, 32) * rng.integers(1, 400, 32)
        y_test, y_pred = rng.poisson(1.5, 8) * 100, rng.uniform(0, 600, 8)
        if np.diff(y_train).any():
            assert rmsse(y_train, y_test, y_pred) == pytest.approx(ns["rmsse"](y_train, y_test, y_pred))
            assert amse(y_train, y_test, y_pred) == pytest.approx(ns["amse"](y_train, y_test, y_pred))
            assert sme(y_train, y_test, y_pred) == pytest.approx(ns["sME"](y_train, y_test, y_pred))
