import numpy as np
import pandas as pd
import pytest

from coldhollow import forecast as fc
from coldhollow.features import CAT_FEATS, build_training_frame


@pytest.fixture(scope="module")
def frame():
    return build_training_frame()


def test_history_keeps_rows_and_matches_same_month_last_year(frame):
    out = fc.add_history_features(frame)
    assert len(out) == len(frame)
    town = out[out["Town"] == out["Town"].iloc[0]].set_index("Reporting Month")
    now, before = pd.Timestamp("2025-07-01"), pd.Timestamp("2024-07-01")
    assert town.loc[now, "log_revenue_last_year"] == town.loc[before, "log_revenue"]


def test_test_year_inputs_do_not_change_when_test_year_data_changes(frame):
    """Scramble everything from the test year: its inputs must be identical."""
    start = pd.Timestamp("2025-10-01")
    changed = frame.copy()
    future = changed["Reporting Month"] >= start
    changed.loc[future, ["log_revenue", "log_listings", "Avg Bedrooms"]] = 999.0
    a = fc.year_ahead_split(fc.add_history_features(frame), "2026-09-01")[1]
    b = fc.year_ahead_split(fc.add_history_features(changed), "2026-09-01")[1]
    cols = fc.FORECAST_FEATS + CAT_FEATS
    pd.testing.assert_frame_equal(a[cols], b[cols])


def test_split_is_strictly_ordered_and_one_year_long(frame):
    train, test = fc.year_ahead_split(fc.add_history_features(frame), "2026-09-01")
    assert train["Reporting Month"].max() < test["Reporting Month"].min()
    assert test["Reporting Month"].nunique() == 12


def test_forecast_uses_no_2025_housing_snapshot():
    assert not any("2025" in c or c == "seasonal_share" for c in fc.FORECAST_FEATS)


def test_fit_and_predict_returns_finite_dollars(frame):
    train, test = fc.year_ahead_split(fc.add_history_features(frame), "2026-09-01")
    model = fc.fit_forecast(train, fc.forecast_pipeline(n_estimators=10, n_jobs=2))
    pred = fc.predict_dollars(model, test)
    assert len(pred) == len(test)
    assert np.isfinite(pred).all() and (pred >= 0).all()
