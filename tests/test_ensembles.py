"""Random Forest trained on dollars: interface and the $0-month bias it fixes."""
import numpy as np
import pytest

from coldhollow.ensembles import (
    dollar_random_forest_pipeline, feature_importances, random_forest_pipeline,
)
from coldhollow.features import build_training_frame
from coldhollow.models import report, split_xy


@pytest.fixture(scope="module")
def fitted():
    X, X_test, y, y_test = split_xy(build_training_frame())
    log_rf = random_forest_pipeline(n_estimators=60).fit(X, y)
    dollar_rf = dollar_random_forest_pipeline(n_estimators=60).fit(X, y)
    return log_rf, dollar_rf, X_test, y_test


def test_predictions_are_log1p_of_non_negative_dollars(fitted):
    _, model, X_test, _ = fitted
    pred = model.predict(X_test)
    trees_in_dollars = model.regressor_.predict(X_test)
    assert (trees_in_dollars >= 0).all()
    np.testing.assert_allclose(np.expm1(pred), trees_in_dollars)


def test_dollar_target_removes_most_of_the_low_bias(fitted):
    log_rf, dollar_rf, X_test, y_test = fitted
    before = report("log", y_test, log_rf.predict(X_test))
    after = report("dollars", y_test, dollar_rf.predict(X_test))
    assert before["Bias_$"] < -200
    assert abs(after["Bias_$"]) < 75
    assert after["MAE_$"] < before["MAE_$"]
    assert after["R2_$"] > before["R2_$"]


def test_feature_importances_accepts_the_dollar_model(fitted):
    table = feature_importances(fitted[1])
    assert table["importance"].sum() == pytest.approx(1.0)
