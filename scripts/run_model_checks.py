"""Reproduce the Module 24 model checks and save them to data/clean/model_checks.csv.

  tuning  settings picked by 3-fold CV on the training rows, scored on the 80/20 test set
  county  whole counties held out (5 folds); settings picked inside each training fold
  years   train on the past, score the next 12 months, for five separate years

Takes seven to eight minutes on a 12-core computer. --jobs sets how many models train at once.
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GridSearchCV, GroupKFold

from coldhollow import forecast as fc
from coldhollow.ensembles import (
    gradient_boosting_pipeline, on_dollars, random_forest_pipeline,
)
from coldhollow.features import CAT_FEATS, NUMERIC_FEATS, TARGET, build_training_frame
from coldhollow.models import report, ridge_pipeline, split_xy

FEATS = NUMERIC_FEATS + CAT_FEATS
DOLLARS = "Random Forest (dollars)"
FORECAST_DOLLARS = "Random Forest (forecast, dollars)"
YEARS = [2022, 2023, 2024, 2025, 2026]
OUT = ROOT / "data" / "clean" / "model_checks.csv"


def _rf(trees: int = 500):
    return random_forest_pipeline(n_estimators=trees).set_params(model__n_jobs=1)


def _fit(kind: str, X, y, tuned: bool, small: bool, cv, groups=None):
    """Fit one model; when tuned, pick settings by CV on X, y only."""
    if kind == "Ridge":
        search, final = ridge_pipeline(), ridge_pipeline()
        grid = {"model__alpha": np.logspace(-3, 3, 13).tolist()}
    elif kind == "Random Forest":
        search, final = _rf(120), _rf()
        grid = {
            "model__min_samples_leaf": [2, 10, 30] if small else [1, 2, 5, 10],
            "model__max_features": [0.4] if small else [0.4, 1.0],
        }
    else:
        search = gradient_boosting_pipeline(n_estimators=300)
        final = gradient_boosting_pipeline(n_estimators=300 if tuned else 500)
        grid = {
            "model__max_depth": [2, 4] if small else [3, 5, 7],
            "model__learning_rate": [0.05] if small else [0.05, 0.1],
        }
    params = {}
    if tuned:
        gs = GridSearchCV(
            search, grid, scoring="neg_root_mean_squared_error", cv=cv, refit=False
        ).fit(X, y, groups=groups)
        params = gs.best_params_
    model = final.set_params(**params).fit(X, y)
    return model, {k.removeprefix("model__"): v for k, v in params.items()}


def _row(check, fold, kind, tuned, y, pred, params=None):
    name = kind if tuned is None else f"{kind} ({'tuned' if tuned else 'default'})"
    return {"check": check, "fold": fold, **report(name, y, pred), "n_test": len(y),
            "settings": str(params) if params else ""}


def _tuning(df, kind, tuned):
    X, X_test, y, y_test = split_xy(df)
    if kind == DOLLARS:
        pred = on_dollars(_rf()).fit(X, y).predict(X_test)
        return _row("tuning", "80/20", kind, None, y_test, pred)
    model, params = _fit(kind, X, y, tuned, False, 3)
    return _row("tuning", "80/20", kind, tuned, y_test, model.predict(X_test), params)


def _county(df, fold, kind, tuned):
    tr, te = list(GroupKFold(5).split(df, groups=df["County"]))[fold]
    train, test = df.iloc[tr], df.iloc[te]
    if kind == DOLLARS:
        pred = on_dollars(_rf()).fit(train[FEATS], train[TARGET]).predict(test[FEATS])
        return _row("county", fold, kind, None, test[TARGET], pred)
    model, params = _fit(
        kind, train[FEATS], train[TARGET], tuned, True, GroupKFold(3), train["County"]
    )
    return _row("county", fold, kind, tuned, test[TARGET], model.predict(test[FEATS]), params)


def _year(hist, year, kind):
    train, test = fc.year_ahead_split(hist, f"{year}-09-01")
    if kind == "Same month last year":
        pred = test["log_revenue_last_year"].to_numpy()
    elif kind == "Random Forest (original)":
        pred = _rf().fit(train[FEATS], train[TARGET]).predict(test[FEATS])
    elif kind == DOLLARS:
        pred = on_dollars(_rf()).fit(train[FEATS], train[TARGET]).predict(test[FEATS])
    else:
        pipe = {
            "Random Forest (forecast)": lambda: fc.forecast_pipeline(n_jobs=1),
            FORECAST_DOLLARS: lambda: on_dollars(fc.forecast_pipeline(n_jobs=1)),
            "Gradient Boosting (exploratory)": fc.median_forecast_pipeline,
        }[kind]()
        model = fc.fit_forecast(train, pipe)
        pred = model.predict(test[fc.FORECAST_FEATS + CAT_FEATS])
    return _row("years", year, kind, None, test[TARGET], pred)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    jobs = ap.parse_args().jobs
    warnings.filterwarnings("ignore")
    df = build_training_frame()
    hist = fc.add_history_features(df)
    ensembles = ["Gradient Boosting", "Random Forest"]
    # Longest jobs first keeps the workers evenly busy.
    work = [delayed(_tuning)(df, k, True) for k in ensembles]
    work += [delayed(_county)(df, f, k, True) for k in ensembles for f in range(5)]
    work += [delayed(_county)(df, f, "Random Forest", False) for f in range(5)]
    work += [
        delayed(_year)(hist, y, k)
        for k in [DOLLARS, FORECAST_DOLLARS,
                  "Random Forest (original)", "Random Forest (forecast)",
                  "Gradient Boosting (exploratory)", "Same month last year"]
        for y in YEARS
    ]
    work += [delayed(_tuning)(df, DOLLARS, False)]
    work += [delayed(_county)(df, f, DOLLARS, False) for f in range(5)]
    work += [delayed(_tuning)(df, k, False) for k in ensembles]
    work += [delayed(_tuning)(df, "Ridge", True)]
    work += [delayed(_county)(df, f, "Ridge", True) for f in range(5)]
    rows = Parallel(n_jobs=jobs, batch_size=1)(work)
    out = pd.DataFrame(rows).sort_values(["check", "model", "fold"], key=lambda s: s.astype(str))
    out.round(4).to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(out)} rows)")


if __name__ == "__main__":
    main()
