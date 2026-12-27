"""Build data/clean/vt_properties.csv.gz: assessment and last sale per Vermont property.

Sources (Vermont Center for Geographic Information open data):
  - Statewide standardized parcels joined to the Grand List  -> assessed value
  - Property Transfer Tax returns, 2019 onward               -> last arm's-length sale

Owner, buyer, and seller names are never requested. Pass --refresh to re-download.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'data' / 'raw' / 'vt_properties'
CLEAN = ROOT / 'data' / 'clean'
BASE = 'https://services1.arcgis.com/BkFxaEFNwHqX3tAw/arcgis/rest/services'
PARCELS = f'{BASE}/FS_VCGI_OPENDATA_Cadastral_VTPARCELS_poly_standardized_parcels_SP_v1/FeatureServer/0/query'
SALES = f'{BASE}/FS_VCGI_OPENDATA_Cadastral_PTTR_point_WM_v1_view/FeatureServer/0/query'
PARCEL_FIELDS = 'GLIST_SPAN,TNAME,E911ADDR,CAT,ACRESGL,GLYEAR,REAL_FLV,LAND_LV,IMPRV_LV'
SALE_FIELDS = 'span,closeDate,ValPdOrTrn,famMemDesc,prTxExDesc,intPrpType,blCn1Desc'
HOME_CATEGORIES = ['R1', 'R2', 'S1', 'S2']


def _get(url: str, **params) -> dict:
    req = Request(f'{url}?{urlencode({"f": "json", **params})}', headers={'User-Agent': 'Mozilla/5.0'})
    for attempt in range(5):
        try:
            with urlopen(req, timeout=120) as r:
                data = json.load(r)
            if 'error' not in data:
                return data
            err = data['error']
        except OSError as e:
            err = e
        time.sleep(2 ** attempt)
    raise RuntimeError(f'{url}: {err}')


def _download(url: str, fields: str, dest: Path, refresh: bool) -> pd.DataFrame:
    if refresh or not dest.exists():
        ids = sorted(_get(url, where='1=1', returnIdsOnly='true')['objectIds'])
        chunks = [ids[i:i + 1000] for i in range(0, len(ids), 1000)]

        def fetch(c: list[int]) -> list[dict]:
            d = _get(url, where=f'OBJECTID>={c[0]} AND OBJECTID<={c[-1]}', outFields=fields, returnGeometry='false')
            rows = [f['attributes'] for f in d['features']]
            if len(rows) != len(c):
                raise RuntimeError(f'expected {len(c)} rows, got {len(rows)}')
            return rows

        with ThreadPoolExecutor(4) as pool:
            rows = [r for part in pool.map(fetch, chunks) for r in part]
        dest.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(dest, index=False)
    return pd.read_csv(dest, dtype={'span': str, 'GLIST_SPAN': str}, low_memory=False)


def _span(s: pd.Series) -> pd.Series:
    digits = s.astype('string').str.replace(r'\D', '', regex=True)
    return digits.where(digits.str.len() == 11)


def build(refresh: bool = False) -> pd.DataFrame:
    p = _download(PARCELS, PARCEL_FIELDS, RAW / 'parcels.csv.gz', refresh)
    s = _download(SALES, SALE_FIELDS, RAW / 'sales.csv.gz', refresh)

    p['span'] = _span(p['GLIST_SPAN'])
    p = p.dropna(subset=['span']).drop_duplicates('span').drop(columns='GLIST_SPAN')
    p['TNAME'] = p['TNAME'].str.strip().str.title().str.replace(r'^Saint ', 'St. ', regex=True)
    p = p.rename(columns={'TNAME': 'town', 'E911ADDR': 'address', 'CAT': 'category', 'ACRESGL': 'acres',
                          'GLYEAR': 'assessment_year', 'REAL_FLV': 'assessed_value',
                          'LAND_LV': 'assessed_land', 'IMPRV_LV': 'assessed_building'})

    s['span'] = _span(s['span'])
    s['last_sale_date'] = pd.to_datetime(s['closeDate'], unit='ms', errors='coerce').dt.date
    s['last_sale_price'] = pd.to_numeric(s['ValPdOrTrn'], errors='coerce')
    # Nominal and family transfers don't reflect market value.
    s = s[(s['last_sale_price'] >= 10_000) & s['famMemDesc'].isna()].dropna(subset=['span', 'last_sale_date'])
    s = s.sort_values('last_sale_date').drop_duplicates('span', keep='last')
    return p.merge(s[['span', 'last_sale_date', 'last_sale_price', 'blCn1Desc']].rename(
        columns={'blCn1Desc': 'building_type'}), on='span', how='left', validate='one_to_one')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--refresh', action='store_true', help='re-download, ignoring cache')
    out = build(ap.parse_args().refresh)
    out.to_csv(CLEAN / 'vt_properties.csv.gz', index=False)
    homes = out[out['category'].isin(HOME_CATEGORIES)]
    print(f'{len(out):,} properties, {len(homes):,} homes, '
          f'{homes["last_sale_price"].notna().mean():.0%} of homes with a sale price')
