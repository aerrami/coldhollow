"""Town-list completeness and calculator request adapter."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from coldhollow.calculator import (
    CLEAN_TOWNS,
    EXAMPLE_TOWN,
    WEB_TOWNS,
    calculator_town_records,
    compute_request,
    load_calculator_towns,
)


ROOT = Path(__file__).resolve().parent.parent


def test_generated_town_records_include_hancock_and_skip_rutland():
    records = calculator_town_records()
    names = [r["town"] for r in records]
    assert "Hancock" in names
    assert "Rutland" not in names
    assert names == sorted(names)
    assert len(records) == 171
    hancock = next(r for r in records if r["town"] == "Hancock")
    assert hancock["county"] == "Addison"
    assert hancock["zhvi"] == 233363
    assert hancock["cla"] == pytest.approx(0.5854)
    assert hancock["all_homes"] == 254
    assert hancock["seasonal_homes"] == 30
    assert hancock["str_share_2025"] == pytest.approx(0.0630, abs=5e-4)
    assert hancock["dist_gmnf_km"] == pytest.approx(51.31)
    assert "esg" not in hancock
    assert "impact_score" not in hancock


def test_both_town_json_files_match_and_include_hancock():
    clean = json.loads(CLEAN_TOWNS.read_text(encoding="utf-8"))
    web = json.loads(WEB_TOWNS.read_text(encoding="utf-8"))
    assert clean == web
    names = {row["town"] for row in clean}
    assert "Hancock" in names
    assert len(clean) == 171
    assert load_calculator_towns() == clean


def test_compute_request_example_town_uses_python_engine():
    result = compute_request(
        {
            "town": EXAMPLE_TOWN,
            "price": 270000,
            "assessed": None,
            "nightly_rate": 365,
            "bedrooms": 3,
            "occupancy_pct": 60,
            "avg_stay_nights": 3,
            "down_payment_pct": 25,
            "loan_rate_annual": 7.2,
            "loan_term_years": 30,
            "cleaning_pct_of_revenue": 27,
            "management_pct_of_revenue": 0,
            "insurance_pct_of_value": 0.5,
            "electric_base_annual": 870,
            "electric_per_bedroom_per_night": 3.9,
            "propane_base_annual": 540,
            "propane_per_bedroom_per_night": 3.35,
            "internet_annual": 740,
            "trash_annual": 530,
            "pest_control_annual": 630,
            "septic_annual": 70,
            "software_subscription_annual": 550,
            "guest_supplies_annual": 1240,
            "grounds_upkeep_annual": 1560,
            "maintenance_reserve_pct_of_value": 1.0,
        }
    )
    assert result["annual_revenue"] == pytest.approx(365 * 365 * 0.60)
    assert result["town"] == "Example Vermont town"
    assert "cash_flow" in result
    assert result["annual_property_tax"] == pytest.approx(270000 * 0.74 * 0.0239)
    assert "esg" not in result
    assert "impact_score" not in result


def test_example_town_has_no_invented_impact_figures():
    assert "all_homes" not in EXAMPLE_TOWN
    assert "str_share_2025" not in EXAMPLE_TOWN
    assert "dist_gmnf_km" not in EXAMPLE_TOWN
    assert "esg" not in EXAMPLE_TOWN
    assert "impact_score" not in EXAMPLE_TOWN
