"""Per-property pro-forma v0 for the ColdHollow STR investment model.

Generalizes Phase 2c's town-level cash flow (``data/clean/vt_town_cash_flow.csv``)
into a parametric calculator that takes a price, a town, and an
:class:`Assumptions` bundle and returns an annual pro-forma with the full
expense stack, headline metrics, and a break-even occupancy.

Phase 2c's single-line opex is still available via
``Assumptions.opex_pct_of_revenue_override``; with that and the
:data:`PHASE_2C_ASSUMPTIONS` bundle the module reproduces Phase 2c within
rounding.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from .data import load_cash_flow, load_property_tax, load_rooms_tax


@dataclass(frozen=True)
class Assumptions:
    """All knobs for a pro-forma run.

    Defaults are investment-sane for rural VT: 25% down, 7.2% 30-yr fixed, and
    an opex stack split into per-turn (scales with bookings) and site-wide
    recurring (doesn't scale with occupancy). Set
    ``opex_pct_of_revenue_override`` to collapse everything into a single
    pct-of-revenue line (Phase 2c mode).

    Operating-cost defaults are illustrative; override them with real quotes.
    """

    down_payment_pct: float = 0.25
    loan_rate_annual: float = 0.072
    loan_term_years: int = 30

    bedrooms: int = 2
    occupancy_pct: float = 0.40
    avg_stay_nights: float = 3.0

    insurance_pct_of_value: float = 0.005
    electric_base_annual: float = 800.0
    electric_per_bedroom_per_night: float = 3.5
    propane_base_annual: float = 500.0
    propane_per_bedroom_per_night: float = 3.0
    internet_annual: float = 720.0
    trash_annual: float = 360.0
    pest_control_annual: float = 300.0
    septic_annual: float = 150.0
    software_subscription_annual: float = 500.0
    guest_supplies_annual: float = 500.0
    management_pct_of_revenue: float = 0.0

    cleaning_pct_of_revenue: float = 0.25

    grounds_upkeep_annual: float = 800.0
    maintenance_reserve_pct_of_value: float = 0.01

    opex_pct_of_revenue_override: float | None = None


@dataclass(frozen=True)
class TownContext:
    """Town-level inputs needed to run a pro-forma for a property there."""

    town: str
    county: str | None
    zhvi: float
    annual_revenue: float
    property_tax_rate_pct: float
    cla: float
    has_local_option_rooms: bool


def town_context(town: str) -> TownContext:
    """Load everything a pro-forma needs for one Vermont town from clean CSVs."""
    cf = load_cash_flow()
    row = cf[cf["town"] == town]
    if row.empty:
        raise KeyError(f"No cash_flow row for town={town!r}")
    row = row.iloc[0]

    rooms = load_rooms_tax()
    rooms_row = rooms[rooms["town"] == town]
    has_local = (
        bool(rooms_row["has_local_option_rooms"].iloc[0])
        if not rooms_row.empty
        else False
    )

    pt = load_property_tax()
    pt_row = pt[pt["town"] == town]
    county = str(pt_row["county"].iloc[0]) if not pt_row.empty else None
    cla = float(pt_row["cla"].iloc[0]) if not pt_row.empty else 1.0

    return TownContext(
        town=town,
        county=county,
        zhvi=float(row["zhvi"]),
        annual_revenue=float(row["annual_rev"]),
        property_tax_rate_pct=float(row["total_nonhomestead_rate"]),
        cla=cla,
        has_local_option_rooms=has_local,
    )


def annual_mortgage_payment(
    loan: float, annual_rate: float, term_years: int
) -> float:
    """Fully-amortizing mortgage, annualized P&I."""
    if loan <= 0:
        return 0.0
    r = annual_rate / 12.0
    n = term_years * 12
    if r == 0:
        monthly = loan / n
    else:
        monthly = loan * r * (1 + r) ** n / ((1 + r) ** n - 1)
    return monthly * 12.0


def _opex_breakdown(
    price: float, revenue: float, a: Assumptions
) -> dict[str, float]:
    if a.opex_pct_of_revenue_override is not None:
        return {"opex_blended": revenue * a.opex_pct_of_revenue_override}
    occupied_nights = 365.0 * a.occupancy_pct
    return {
        "insurance": price * a.insurance_pct_of_value,
        "electric": a.electric_base_annual + a.electric_per_bedroom_per_night * a.bedrooms * occupied_nights,
        "propane": a.propane_base_annual + a.propane_per_bedroom_per_night * a.bedrooms * occupied_nights,
        "internet": a.internet_annual,
        "trash": a.trash_annual,
        "pest_control": a.pest_control_annual,
        "septic": a.septic_annual,
        "software_subscription": a.software_subscription_annual,
        "guest_supplies": a.guest_supplies_annual,
        "management": revenue * a.management_pct_of_revenue,
        "cleaning": revenue * a.cleaning_pct_of_revenue,
        "grounds_upkeep": a.grounds_upkeep_annual,
        "maintenance_reserve": price * a.maintenance_reserve_pct_of_value,
    }


def compute(
    price: float,
    town: TownContext,
    assumptions: Assumptions = Assumptions(),
    revenue_multiplier: float = 1.0,
    assessed_value: float | None = None,
    nightly_rate: float | None = None,
) -> dict[str, Any]:
    """Annual pro-forma for one property.

    ``revenue_multiplier`` scales the town's annual revenue to represent the
    property's positioning vs. the town median (1.0 = median property).

    ``nightly_rate``, when set, replaces that town-median path: annual
    revenue becomes ``nightly_rate * 365 * occupancy_pct``. The calculator
    uses this ADR × occupancy path; notebooks that pass a town median keep
    using ``revenue_multiplier``.

    ``assessed_value`` is the town-grand-list value the property is taxed on.
    When None, it is estimated as ``price * town.cla``, because Vermont tax
    rates apply to assessed value rather than market value.
    """
    a = assumptions
    down_payment = price * a.down_payment_pct
    loan = price - down_payment
    occupied_nights = 365.0 * a.occupancy_pct
    if nightly_rate is not None:
        revenue = float(nightly_rate) * occupied_nights
    else:
        revenue = town.annual_revenue * revenue_multiplier

    mortgage = annual_mortgage_payment(
        loan, a.loan_rate_annual, a.loan_term_years
    )
    tax_base = assessed_value if assessed_value is not None else price * town.cla
    property_tax = tax_base * (town.property_tax_rate_pct / 100.0)
    opex_detail = _opex_breakdown(price, revenue, a)
    operating_expenses = sum(opex_detail.values())

    noi = revenue - property_tax - operating_expenses
    cash_flow = noi - mortgage

    cap_rate = noi / price if price > 0 else float("nan")
    cash_on_cash = cash_flow / down_payment if down_payment > 0 else float("nan")
    dscr = noi / mortgage if mortgage > 0 else float("inf")

    be_cost = mortgage + property_tax + operating_expenses
    break_even_revenue_ratio = be_cost / revenue if revenue > 0 else float("inf")

    return {
        "town": town.town,
        "county": town.county,
        "price": price,
        "down_payment": down_payment,
        "loan": loan,
        "annual_revenue": revenue,
        "annual_mortgage": mortgage,
        "annual_property_tax": property_tax,
        "annual_opex": operating_expenses,
        "opex_detail": opex_detail,
        "noi": noi,
        "cash_flow": cash_flow,
        "cap_rate": cap_rate,
        "cash_on_cash": cash_on_cash,
        "dscr": dscr,
        "break_even_revenue_ratio": break_even_revenue_ratio,
        "occupied_nights": occupied_nights,
        "turns": (occupied_nights / a.avg_stay_nights) if a.avg_stay_nights > 0 else 0.0,
        "nightly_rate": nightly_rate,
    }


def scenario_bands(
    price: float,
    town: TownContext,
    assumptions: Assumptions = Assumptions(),
    low: float = 0.80,
    high: float = 1.20,
) -> pd.DataFrame:
    """Low / base / high revenue scenarios in one tidy table."""
    rows = []
    for label, mult in [("low", low), ("base", 1.0), ("high", high)]:
        r = compute(price, town, assumptions, revenue_multiplier=mult)
        rows.append(
            {
                "scenario": label,
                "revenue_multiplier": mult,
                "annual_revenue": r["annual_revenue"],
                "cash_flow": r["cash_flow"],
                "cap_rate": r["cap_rate"],
                "cash_on_cash": r["cash_on_cash"],
                "dscr": r["dscr"],
            }
        )
    return pd.DataFrame(rows)


PHASE_2C_ASSUMPTIONS: Assumptions = Assumptions(
    down_payment_pct=0.20,
    loan_rate_annual=0.07220,
    loan_term_years=30,
    opex_pct_of_revenue_override=0.20,
)
"""Phase 2c reproducibility bundle: 20% DP, 7.22% 30-yr, 20% blended opex.

Rate 7.22% matches ``annual_mortgage / loan = 0.081617`` on every row of
``data/clean/vt_town_cash_flow.csv``.
"""
