"""Calculator request adapter around :func:`coldhollow.proforma.compute`.

The web page posts form values here. Percents arrive as 25 / 7.2 / 0.5
(the HTML inputs) and are converted to fractions before the engine runs.
Town records come from the calculator JSON, so the made-up example town
works without a cash-flow CSV row.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from .data import load_cash_flow, load_housing_stock, load_osm_features, load_property_tax
from .proforma import Assumptions, TownContext, compute

ROOT = Path(__file__).resolve().parent.parent
CLEAN_TOWNS = ROOT / "data" / "clean" / "vt_towns_for_calculator.json"
WEB_TOWNS = ROOT / "web" / "calculator" / "towns.json"

EXAMPLE_TOWN: dict[str, Any] = {
    "town": "Example Vermont town",
    "county": "",
    "zhvi": 395000,
    "annual_rev": 19900,
    "total_nonhomestead_rate": 2.39,
    "local_option_rooms": 0,
    "cla": 0.74,
}

# HTML percent inputs -> Assumptions fractions
_PCT_FIELDS = {
    "down_payment_pct": "down_payment_pct",
    "loan_rate_annual": "loan_rate_annual",
    "occupancy_pct": "occupancy_pct",
    "insurance_pct_of_value": "insurance_pct_of_value",
    "management_pct_of_revenue": "management_pct_of_revenue",
    "cleaning_pct_of_revenue": "cleaning_pct_of_revenue",
    "maintenance_reserve_pct_of_value": "maintenance_reserve_pct_of_value",
}


def town_from_record(rec: dict[str, Any]) -> TownContext:
    county = rec.get("county") or None
    return TownContext(
        town=str(rec["town"]),
        county=str(county) if county else None,
        zhvi=float(rec["zhvi"]),
        annual_revenue=float(rec["annual_rev"]),
        property_tax_rate_pct=float(rec["total_nonhomestead_rate"]),
        cla=float(rec["cla"]),
        has_local_option_rooms=bool(rec.get("local_option_rooms")),
    )


def _optional_float(value: Any, digits: int | None = None) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)) or pd.isna(value):
        return None
    number = float(value)
    return round(number, digits) if digits is not None else number


def _housing_by_town() -> dict[str, dict[str, Any]]:
    stock = load_housing_stock()
    towns = stock[stock["Geography type"] == "Town"]
    out: dict[str, dict[str, Any]] = {}
    for rec in towns.to_dict(orient="records"):
        homes = _optional_float(rec["All homes (Occupied and Vacant)"])
        seasonal = _optional_float(rec["Seasonal Homes"])
        seasonal_share = None
        if homes and seasonal is not None:
            seasonal_share = seasonal / homes
        out[str(rec["Location"])] = {
            "all_homes": None if homes is None else int(round(homes)),
            "seasonal_homes": None if seasonal is None else int(round(seasonal)),
            "seasonal_share": _optional_float(seasonal_share, 4),
            "str_share_2025": _optional_float(rec["STR % of All Homes 2025"], 4),
            "active_strs_2025": _optional_float(rec["Active STRs 2025-Sept"], 1),
        }
    return out


def _osm_by_town() -> dict[str, dict[str, Any]]:
    feat = load_osm_features()
    out: dict[str, dict[str, Any]] = {}
    for rec in feat.itertuples(index=False):
        out[str(rec.town)] = {
            "dist_ski_km": _optional_float(rec.dist_ski_km, 2),
            "n_trailheads_15km": _optional_float(rec.n_trailheads_15km, 0),
            "dist_lake_km": _optional_float(rec.dist_lake_km, 2),
            "dist_gmnf_km": _optional_float(rec.dist_gmnf_km, 2),
            "dist_boston_km": _optional_float(rec.dist_boston_km, 1),
            "dist_montreal_km": _optional_float(rec.dist_montreal_km, 1),
        }
    return out


def calculator_town_records(
    cash_flow: pd.DataFrame | None = None,
    property_tax: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Towns with a matched ZHVI, revenue, tax rate, and CLA, sorted by name."""
    cf = load_cash_flow() if cash_flow is None else cash_flow
    pt = load_property_tax() if property_tax is None else property_tax
    tax = pt.dropna(subset=["town", "cla", "total_nonhomestead_rate"]).copy()
    tax["town"] = tax["town"].astype(str)
    merged = cf.merge(
        tax[["town", "county", "cla"]],
        on="town",
        how="inner",
        suffixes=("", "_tax"),
    )
    if "cla_tax" in merged.columns:
        merged["cla"] = merged["cla"].fillna(merged["cla_tax"])
    housing = _housing_by_town()
    osm = _osm_by_town()
    rows: list[dict[str, Any]] = []
    for rec in merged.itertuples(index=False):
        if pd.isna(rec.total_nonhomestead_rate) or pd.isna(rec.cla):
            continue
        county = getattr(rec, "county", None)
        if county is None or (isinstance(county, float) and pd.isna(county)):
            county = getattr(rec, "county_tax", "") or ""
        town = str(rec.town)
        row = {
            "town": town,
            "county": "" if pd.isna(county) else str(county),
            "zhvi": int(round(float(rec.zhvi))),
            "annual_rev": int(round(float(rec.annual_rev))),
            "total_nonhomestead_rate": round(float(rec.total_nonhomestead_rate), 4),
            "local_option_rooms": int(rec.local_option_rooms)
            if not pd.isna(rec.local_option_rooms)
            else 0,
            "cla": round(float(rec.cla), 4),
        }
        row.update(housing.get(town, {}))
        row.update(osm.get(town, {}))
        rows.append(row)
    rows.sort(key=lambda r: r["town"])
    return rows


def write_calculator_towns(records: list[dict[str, Any]] | None = None) -> list[Path]:
    """Write the same town list to the clean-data and web copies."""
    records = calculator_town_records() if records is None else records
    payload = json.dumps(records, indent=2) + "\n"
    written = []
    for path in (CLEAN_TOWNS, WEB_TOWNS):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")
        written.append(path)
    return written


def load_calculator_towns(path: Path | None = None) -> list[dict[str, Any]]:
    target = CLEAN_TOWNS if path is None else path
    return json.loads(target.read_text(encoding="utf-8"))


def _pct(value: Any) -> float:
    return float(value) / 100.0


def assumptions_from_payload(payload: dict[str, Any]) -> Assumptions:
    kwargs: dict[str, Any] = {}
    for src, dest in _PCT_FIELDS.items():
        if src in payload and payload[src] is not None:
            kwargs[dest] = _pct(payload[src])
    passthrough = (
        "loan_term_years",
        "bedrooms",
        "avg_stay_nights",
        "electric_base_annual",
        "electric_per_bedroom_per_night",
        "propane_base_annual",
        "propane_per_bedroom_per_night",
        "internet_annual",
        "trash_annual",
        "pest_control_annual",
        "septic_annual",
        "software_subscription_annual",
        "guest_supplies_annual",
        "grounds_upkeep_annual",
    )
    int_fields = {"loan_term_years", "bedrooms"}
    for key in passthrough:
        if key in payload and payload[key] is not None:
            kwargs[key] = int(payload[key]) if key in int_fields else float(payload[key])
    return Assumptions(**kwargs)


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and (math.isinf(value) or math.isnan(value)):
        return None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def compute_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Run one calculator form submission through the Python engine."""
    town_rec = payload["town"]
    if isinstance(town_rec, str):
        towns = {t["town"]: t for t in load_calculator_towns()}
        towns[EXAMPLE_TOWN["town"]] = EXAMPLE_TOWN
        if town_rec not in towns:
            raise KeyError(f"Unknown town {town_rec!r}")
        town_rec = towns[town_rec]
    town = town_from_record(town_rec)
    assumptions = assumptions_from_payload(payload)
    assessed = payload.get("assessed")
    assessed_value = None if assessed in (None, "") else float(assessed)
    nightly_rate = payload.get("nightly_rate")
    result = compute(
        float(payload["price"]),
        town,
        assumptions,
        assessed_value=assessed_value,
        nightly_rate=None if nightly_rate in (None, "") else float(nightly_rate),
    )
    turns = result["turns"]
    cleaning = result["opex_detail"].get("cleaning", 0.0)
    result["cleaning_per_turn"] = (cleaning / turns) if turns else 0.0
    result["total_opex"] = result["annual_opex"]
    return _json_safe(result)
