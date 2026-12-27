"""Mortgage math, CLA property tax, and Phase 2c reproduction."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from coldhollow.data import load_cash_flow
from coldhollow.proforma import (
    PHASE_2C_ASSUMPTIONS,
    Assumptions,
    TownContext,
    annual_mortgage_payment,
    compute,
    town_context,
)


def test_mortgage_zero_loan_is_zero():
    assert annual_mortgage_payment(0, 0.072, 30) == 0.0
    assert annual_mortgage_payment(-10, 0.072, 30) == 0.0


def test_mortgage_zero_rate_is_straight_line():
    # $360,000 over 30 years, no interest -> $1,000/month -> $12,000/year
    assert annual_mortgage_payment(360_000, 0.0, 30) == pytest.approx(12_000.0)


def test_mortgage_matches_standard_amortization():
    loan = 186_690.544  # Hancock Phase 2c loan on $233,363.18 at 20% down
    annual = annual_mortgage_payment(loan, 0.07220, 30)
    r = 0.07220 / 12
    n = 360
    monthly = loan * r * (1 + r) ** n / ((1 + r) ** n - 1)
    assert annual == pytest.approx(monthly * 12)
    assert annual == pytest.approx(15_237.14, abs=1.0)


def test_hancock_cla_tax_uses_assessed_value():
    ctx = town_context("Hancock")
    result = compute(ctx.zhvi, ctx, PHASE_2C_ASSUMPTIONS)
    expected_tax = ctx.zhvi * ctx.cla * (ctx.property_tax_rate_pct / 100.0)
    assert ctx.cla == pytest.approx(0.5854)
    assert result["annual_property_tax"] == pytest.approx(expected_tax)
    assert result["annual_property_tax"] == pytest.approx(4081.52, abs=0.05)
    # Market-value tax would be ~$6,972; the CLA correction is the point.
    market_tax = ctx.zhvi * (ctx.property_tax_rate_pct / 100.0)
    assert result["annual_property_tax"] < market_tax - 1000


def test_assessed_value_override_beats_price_times_cla():
    town = TownContext("X", None, 200_000, 30_000, 2.0, 0.5, False)
    auto = compute(200_000, town, PHASE_2C_ASSUMPTIONS)
    override = compute(200_000, town, PHASE_2C_ASSUMPTIONS, assessed_value=80_000)
    assert auto["annual_property_tax"] == pytest.approx(200_000 * 0.5 * 0.02)
    assert override["annual_property_tax"] == pytest.approx(80_000 * 0.02)


def test_phase2c_reproduces_cash_flow_csv():
    cf = load_cash_flow()
    checked = 0
    for row in cf.itertuples(index=False):
        if pd.isna(row.cash_flow) or pd.isna(row.cla):
            continue
        ctx = town_context(row.town)
        result = compute(ctx.zhvi, ctx, PHASE_2C_ASSUMPTIONS)
        assert result["annual_property_tax"] == pytest.approx(row.annual_prop_tax, abs=0.05)
        assert result["annual_mortgage"] == pytest.approx(row.annual_mortgage, abs=1.0)
        assert result["cash_flow"] == pytest.approx(row.cash_flow, abs=1.0)
        assert result["dscr"] == pytest.approx(row.dscr, abs=0.01)
        checked += 1
    assert checked == 171


def test_nightly_rate_path_sets_revenue_from_adr_and_occupancy():
    town = TownContext("X", None, 200_000, 10_000, 2.0, 1.0, False)
    assumptions = Assumptions(occupancy_pct=0.50)
    result = compute(200_000, town, assumptions, nightly_rate=200.0)
    assert result["annual_revenue"] == pytest.approx(200.0 * 365 * 0.50)
    assert result["occupied_nights"] == pytest.approx(182.5)


def test_rich_defaults_are_not_the_phase2c_twenty_percent_bucket():
    ctx = town_context("Hancock")
    rich = compute(ctx.zhvi, ctx, Assumptions())
    assert rich["annual_opex"] / rich["annual_revenue"] > 0.35
    assert rich["cash_flow"] < 0
    assert math.isfinite(rich["dscr"])
