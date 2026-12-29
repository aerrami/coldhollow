"""Year-ahead revenue forecast for towns that already have STR history.

Every numeric input is at least 12 months old at the forecast month, so the
model uses only what a buyer would know a year ahead. For towns without
history, use the Random Forest in :mod:`coldhollow.ensembles`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.pipeline import Pipeline

from .features import CAT_FEATS, TARGET
from .models import RANDOM_STATE, make_preprocessor

HORIZON_MONTHS = 12
FORECAST_FEATS: list[str] = [
    "bedrooms_last_year",
    "year",
    "log_listings_last_year",
    "log_revenue_last_year",
    "log_revenue_prior_12mo_avg",
]


def _lagged(df: pd.DataFrame, col: str, months: int, name: str) -> pd.DataFrame:
    out = df[["Town", "Reporting Month", col]].rename(columns={col: name})
    out["Reporting Month"] = out["Reporting Month"] + pd.DateOffset(months=months)
    return out


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add each town's own history, lagged by 12 months or more.

    ``log_revenue_prior_12mo_avg`` averages the months 12 to 23 months back.
    Rows without a value 12 months earlier get NaN.
    """
    keys = ["Town", "Reporting Month"]
    out = df.copy()
    for col, name in [
        ("Avg Bedrooms", "bedrooms_last_year"),
        ("log_listings", "log_listings_last_year"),
        (TARGET, "log_revenue_last_year"),
    ]:
        out = out.merge(
            _lagged(df, col, HORIZON_MONTHS, name), on=keys, how="left", validate="1:1"
        )
    lags = pd.concat(
        [
            out[keys]
            .merge(_lagged(df, TARGET, m, "value"), on=keys, how="left")["value"]
            .rename(m)
            for m in range(HORIZON_MONTHS, HORIZON_MONTHS + 12)
        ],
        axis=1,
    )
    out["log_revenue_prior_12mo_avg"] = lags.mean(axis=1)
    return out


def forecast_pipeline(n_estimators: int = 500, n_jobs: int = -1) -> Pipeline:
    """Random Forest on :data:`FORECAST_FEATS` plus county and season."""
    return Pipeline(
        [
            ("pre", make_preprocessor(FORECAST_FEATS)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    min_samples_leaf=2,
                    n_jobs=n_jobs,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def median_forecast_pipeline() -> Pipeline:
    """Exploratory alternative: gradient boosting on absolute error."""
    return Pipeline(
        [
            ("pre", make_preprocessor(FORECAST_FEATS).set_params(sparse_threshold=0)),
            (
                "model",
                HistGradientBoostingRegressor(
                    loss="absolute_error",
                    max_iter=300,
                    learning_rate=0.05,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def year_ahead_split(
    df: pd.DataFrame, end: str | pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on everything before the 12 months ending at ``end``; test on those 12.

    ``df`` must come from :func:`add_history_features`. Test rows without a
    value from the year before are dropped, so a model and the
    same-month-last-year guess are scored on identical rows.
    """
    end = pd.Timestamp(end)
    start = end - pd.DateOffset(months=HORIZON_MONTHS - 1)
    month = df["Reporting Month"]
    has_history = df["log_revenue_last_year"].notna()
    train = df[month < start]
    test = df[(month >= start) & (month <= end) & has_history]
    return train, test


def fit_forecast(train: pd.DataFrame, pipeline: Pipeline | None = None) -> Pipeline:
    """Fit on the rows that have last year's value."""
    rows = train[train["log_revenue_last_year"].notna()]
    pipe = forecast_pipeline() if pipeline is None else pipeline
    return pipe.fit(rows[FORECAST_FEATS + CAT_FEATS], rows[TARGET])


def predict_dollars(pipeline: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """Predicted median revenue in dollars per month."""
    return np.expm1(pipeline.predict(df[FORECAST_FEATS + CAT_FEATS]))
