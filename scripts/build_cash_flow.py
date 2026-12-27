"""Rebuild data/clean/vt_town_cash_flow.csv and its ranking chart (Phase 2c).

Vermont nonhomestead rates are already divided by each town's Common Level of
Appraisal (CLA), so they apply to assessed value (market value x CLA), not to
market value.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / 'data' / 'clean'
OPEX_SHARE = 0.20


def build(opex_share: float = OPEX_SHARE) -> pd.DataFrame:
    df = pd.read_csv(CLEAN / 'vt_town_cash_flow.csv').drop(columns=['cla', 'assessed_value'], errors='ignore')
    cla = pd.read_csv(CLEAN / 'vt_property_tax.csv')[['town', 'cla']]
    df = df.merge(cla, on='town', how='left', validate='one_to_one')

    df['assessed_value'] = df['zhvi'] * df['cla']
    df['annual_prop_tax'] = df['assessed_value'] * df['total_nonhomestead_rate'] / 100
    df['annual_opex'] = df['annual_rev'] * opex_share
    df['noi'] = df['annual_rev'] - df['annual_prop_tax'] - df['annual_opex']
    df['cap_rate'] = df['noi'] / df['zhvi']
    df['cash_flow'] = df['noi'] - df['annual_mortgage']
    df['cash_on_cash'] = df['cash_flow'] / df['downpayment']
    df['dscr'] = df['noi'] / df['annual_mortgage']
    return df


def plot(df: pd.DataFrame) -> None:
    top = df.nlargest(20, 'cash_on_cash').iloc[::-1].copy()
    # Display label only; the cash-flow table still stores the town row under its source name.
    top['display'] = top['town'].where(top['town'] != 'Hancock', 'A small town in VT')
    pct = top['cash_on_cash'] * 100
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top['display'], pct, height=0.7, color=['#2D5234' if v > 0 else '#8B2F26' for v in pct])
    for i, v in enumerate(pct):
        ax.annotate(f'{v:+.1f}%', (v, i), xytext=(4 if v > 0 else -4, 0), textcoords='offset points',
                    va='center', ha='left' if v > 0 else 'right', fontsize=9)
    ax.axvline(0, color='#1A1F17', linewidth=1)
    ax.margins(x=0.12)
    ax.set_xlabel('Cash-on-cash return (%)')
    ax.set_title(f'Top 20 Vermont towns by cash-on-cash return\n'
                 f'{(df["cash_flow"] > 0).sum()} of {df["cash_flow"].notna().sum()} towns are cash-flow positive '
                 f'(20% down, 20% operating costs)', loc='left')
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    fig.tight_layout()
    fig.savefig(ROOT / 'images' / 'cash_on_cash_ranking.png', dpi=130)


if __name__ == '__main__':
    out = build()
    out.to_csv(CLEAN / 'vt_town_cash_flow.csv', index=False)
    plot(out)
    print(f'{(out["cash_flow"] > 0).sum()} of {out["cash_flow"].notna().sum()} towns cash-flow positive')
