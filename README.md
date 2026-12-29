# ColdHollow

**Rural Vermont short-term-rental investment model, built on free public data.** Berkeley ML AI Capstone.

- **Module 20.1 baseline notebook:** [notebooks/capstone_eda.ipynb](notebooks/capstone_eda.ipynb)
- **Module 24 ensemble notebook:** [notebooks/module_24_ensembles.ipynb](notebooks/module_24_ensembles.ipynb) — Random Forest trained on dollars misses by about **$598/month**, against $915 for a simple season median and $885 for the best linear model. In counties it has never seen, the miss is about **$832/month**. For towns with history, repeating last year's month is as accurate in dollars as the forecast model.
- **Pro-forma notebook:** [notebooks/25_proforma_v0.ipynb](notebooks/25_proforma_v0.ipynb) — cash flow under full running costs.
- **Phase 2 progress:** Zillow home values ([Phase 2a](#phase-2-enrichment-zillow-home-values)), OpenStreetMap town-attraction features ([Phase 2b](#phase-2b-openstreetmap-town-attraction-features)), and now VT property tax + rooms tax + FRED mortgage rates ([Phase 2c](#phase-2c-operating-costs-and-cash-on-cash-roi)) merged into the panel. Two cost models, two headlines: at a **20% opex bucket**, **7 of 171** towns cash-flow and a small town in Vermont is #1; with the **itemized opex stack** at town-median revenue and 40% occupancy, **0 of 171** towns cash-flow, and that small town’s DSCR is **0.55**.
- **Calculator:** `python scripts/serve_calculator.py` serves the Vermont STR pro-forma page. Every figure is computed by `coldhollow.proforma`.
- **Package:** `pip install -e .` installs `coldhollow` — flat modules for data loading (`coldhollow.data`), feature engineering (`coldhollow.features`), the Ridge baseline (`coldhollow.models`), Module 24 ensembles (`coldhollow.ensembles`), the year-ahead forecast (`coldhollow.forecast`), and the pro-forma engine (`coldhollow.proforma`). The Module 24 notebook is deliberately thin because the models are reproducible from a few lines of API.

## Plain-English summary
- **What it does:** estimates what a typical short-term rental earns in a Vermont town, then works out whether that income covers the mortgage, taxes and running costs. It uses only free public data.
- **How good it is:** the best model's typical miss is about **$598 a month**, against $915 for simply using the season's typical figure. For a county it has never seen, expect a miss of about **$832 a month**.
- **Where it falls short:** if a town already has rental history, last year's figure for the same month is as good a guess in dollars as the model.
- **What it says about buying:** at typical town revenue, home prices and full running costs, **none of the 171 towns** analyzed covers its costs. A buyer needs to do clearly better than the town's typical rental, or pay less.

These are town-level estimates, not a prediction for any one property and not financial advice.

## Research question
Can a model built only on public data accurately predict the revenue and return of a short-term rental in rural central Vermont — using a small town in Vermont as a case study of small-town dynamics — and do its predictions hold up in other rural areas with similar characteristics?

## Why this matters
Buying a rental property is one of the largest financial decisions most people make, and in rural Vermont it is largely guesswork. Paid tools like AirDNA cost hundreds of dollars a year and are weakest in small towns where there are few rentals to compare. Buyers end up trusting sellers' optimistic projections or their own instincts, so overpaying can mean years of negative cash flow while real opportunities stay hidden. A free, transparent tool that reports a realistic revenue range instead of a single number helps ordinary buyers avoid overpaying and spot good deals, and helps lenders and small towns read the same economics the same way.

## Social and environmental impact
ColdHollow is an investment model. It does not publish an ESG score, a weighted impact index, or a composite rating. Social impact and environmental impact are reported separately, using figures already in this repository or from public sources cited below. A factor with no source on hand is listed as not yet measured.

### Social impact
Short-term rentals sit inside a small town's housing stock and tourism economy. The figures below describe that setting. They are not a social score.

**Housing.** The project's VHFA housing-stock table (`data/clean/vhfa_str_to_all_homes_by_town.csv`) records Vermont at **337,072** homes, of which **50,742** are seasonal homes (**15.1%**) and **11,935** were active short-term rentals in September 2025 (**3.5%** of homes). Across the 185 towns with a recorded 2025 STR share, the median town share is **2.4%**, and **40** towns are at or above **5%**. The case-study small town in Vermont has **254** homes, **16** active STRs in September 2025 (**6.3%** of homes), and **30** seasonal homes (**11.8%**). Its September STR count rose from **6** in 2019 to **16** in 2025. Finding 4 still holds: STR share barely moves predicted revenue once county and supply are in the model. Share is a housing-context figure here, not a revenue driver.

VHFA's December 8, 2025 analysis, read at [vhfa.org](https://vhfa.org/news/blog/vhfa-data-analysis-uncovers-new-trends-within-vermont-vacation-rentals), reports **16,000** distinct whole-unit listings from September 2024 to September 2025, about **4.6%** of state housing stock, with **10,000 to 12,000** homes available per month, about **3.5%**. VHFA compares Vermont's monthly STR share, about **3.5%**, with a U.S. figure of **1.2%**. VHFA also reports that STRs are often used for tourism, are not under Vermont landlord-tenant law, and that **70%** of listings in that year were available 90 or more days. In a sample of 9,000 listings with identifiable host locations, **60%** listed Vermont as the host's primary location. A July 29, 2025 VHFA note, read at [vhfa.org](https://vhfa.org/news/blog/vermont-visitors-new-data-short-term-rentals-and-vacation-homes), says about **12,000** homes were available to visitors and that vacation homes have been about **15%** of Vermont housing stock. That note says local housing shortages have prompted community discussion. It does not give a shortage count, and this project does not measure displacement.

**Town economics already in the model.** Phase 2c counts property tax, the **9%** state rooms tax, and a **1%** local-option rooms tax in **47** towns. Those lines are public revenue attached to a listing. The project does not total rooms-tax collections. Cash-flow results describe whether a town-median listing covers today's costs: under the 20% operating-cost screen, **7 of 171** towns cash-flow; under the itemized stack at town-median revenue and 40% occupancy, **0 of 171** towns cash-flow. That is investor cash flow, not a measure of wages, local hiring, or visitor spending kept in town.

**Not yet measured for social impact:** jobs and wages tied to STRs, year-round rental conversions, displacement counts, school enrollment, neighbor complaints, and the share of visitor spending that stays in a small town.

### Environmental impact
The public model records landscape and trip context, and it records utility costs in dollars. It does not measure energy use, emissions, water, waste, or habitat change.

**What the project already records.** Phase 2b uses OpenStreetMap distances and counts for ski areas, lakes, trailheads, and the Green Mountain National Forest, plus great-circle distance to Boston, New York, and Montreal. Those features describe tourism access and trip length. They are not an environmental-impact measure. For the case-study small town, the OSM table records **4.2 km** to the nearest ski area, **3** ski areas within 25 km, **34** trailheads within 15 km, **4.5 km** to the nearest named water body, **51 km** to the center point of the Green Mountain National Forest (not its edge), **229 km** to Boston, and **185 km** to Montreal. Seasonality is large in the revenue model: mud season about **74% below** the Vermont baseline town-month, foliage about **135% above**, summer about **98% above**. That is demand timing, not an emissions inventory.

**Operating costs are dollars, not resource use.** The calculator and itemized stack include electric, propane, trash, septic, and grounds upkeep as costs. The Phase 2c screen uses a **20%** operating-cost bucket. The itemized case for the small town at its ZHVI reports opex of **$17,360**, about **59%** of revenue. Those figures do not convert to kilowatt-hours, gallons, or tons.

**Not yet measured for environmental impact:** electricity and heating fuel use, greenhouse-gas emissions, water use, wastewater beyond the septic cost line, solid-waste tons, road or trail congestion, habitat effects, and flood exposure in this public repository.

The [calculator](#how-to-reproduce) shows the selected town's housing-share and OSM context beside the cash-flow result. It does not turn those figures into a score.

## Data
Vermont short-term rental data from the **Vermont Housing Finance Agency** (VHFA, `housingdata.org`), sourced via AirDNA and published through a Tableau Public workbook titled *STR Snapshot*. This notebook reads the Hyper extract bundled inside the downloaded `.twbx` (the uncompressed CSV in the Tableau toolbar is a single-month crosstab; the Hyper extract has the full panel).

Three tables in `data/clean/`:

| File | Rows | Cols | Grain |
|---|---|---|---|
| `vhfa_sheet1.csv` | 20,604 | 16 | Town × reporting month — median revenue, avg occupancy, avg bedrooms, active listings, reservations |
| `vhfa_reserved_only.csv` | 20,281 | 13 | Same panel, reserved listings only (sanity check) |
| `vhfa_str_to_all_homes_by_town.csv` | 265 | 26 | Town housing stock, STR counts by year, STR share of all homes |

Coverage is January 2018 through September 2026 across 202 Vermont towns (including **a small town in Vermont, with 105 months of its own data**). Inside Airbnb does not publish Vermont listings in its free dataset — verified against the city list at `insideairbnb.com/get-the-data/` — so VHFA is the best free Vermont-specific source.

## Approach
- **Target:** `log1p(Median Revenue)` per town-month. Log-dollar scale is the natural one for a tool whose users read percentages ("this town runs 30% above the state median").
- **Features:** `log_listings`, `Avg Bedrooms`, `str_share_2025`, `str_growth_2019_2025`, `seasonal_share`, `year`, `County`, and a `season` bin (`winter_ski`, `mud_season`, `summer`, `foliage`, `shoulder`) that matches how Vermont STR demand actually moves. `Avg Occupancy Rate` is deliberately **excluded** — a buyer does not know future occupancy, and using it as a feature would leak the answer and inflate apparent accuracy.
- **Pipeline:** `StandardScaler` on the numeric block, `OneHotEncoder` on the categorical block, Ridge on top.
- **Tuning:** 5-fold cross-validated grid search on `alpha` over a log grid.
- **Split:** 80 / 20 random split, seeded. Whole-county and future-month tests are in the Module 24 model checks below.
- **Evaluation metric:** RMSE on log-revenue is the metric the Module 20.1 baseline is tuned on (it penalizes multiplicative error on a target that spans $0 to $35,000/month, so a baseline that predicts the right order of magnitude everywhere beats one that nails ski towns and misses rural towns in the same direction). Final comparisons use dollars (R², typical miss and average bias), because the log scale is dominated by $0 months.

## Results

| Model | R² ($) | Typical miss, MAE ($) | Average bias ($) | R² (log) | MAPE (%) |
|---|---|---|---|---|---|
| Mean baseline (log scale) | -0.43 | $1,159 | -$900 | 0.00 | 123.4 |
| Season median | 0.11 | $915 | -$205 | 0.03 | 136.4 |
| Ridge (CV-tuned, α=10) | -0.14 | $981 | -$600 | 0.175 | 87.9 |
| Ridge trained on dollars | 0.22 | $885 | +$2 | -0.01 | 161.1 |
| Gradient Boosting (Module 24) | 0.31 | $767 | -$352 | 0.408 | 62.3 |
| Random Forest, log target (Module 24) | 0.53 | $626 | -$280 | **0.444** | **56.0** |
| **Random Forest, dollar target (Module 24)** | **0.60** | **$598** | +$19 | 0.282 | 77.2 |

**The Module 20.1 baseline.** Ridge moves R² on log revenue from 0 to **0.175**, so public data carries signal. In dollars it is weak: it misses by $981 a month, worse than the season's median ($915), because it guesses about $600 too low on average. Plain linear regression scores the same as Ridge.

**Why the log score misleads.** About 7% of town-months have a $0 median, and on the log scale they sit far from all others. The log-trained Random Forest's 0.444 depends heavily on spotting them: on the remaining months alone it scores **-0.31**. Trained on dollars, the same forest scores 0.50 on those months, removes nearly all the low bias and has the smallest typical miss. The trade-off is a higher percentage error. Dollar scores are therefore the ones to compare.

**Model checks.** `python scripts/run_model_checks.py` reproduces all three (seven to eight minutes) and saves them to `data/clean/model_checks.csv`.

*Tuning* adds little to the log-trained Random Forest ($626 to $625) and more to Gradient Boosting ($767 to $688).

*Unseen counties.* Five folds, each holding out 2–3 whole counties:

| Model | R² ($) | MAE ($) | Bias ($) | R² (log) |
|---|---|---|---|---|
| Ridge (tuned) | -0.20 | $1,017 | -$749 | 0.141 |
| Gradient Boosting (tuned) | 0.17 | $856 | -$378 | 0.270 |
| Random Forest (log, tuned) | 0.22 | $835 | -$452 | 0.281 |
| **Random Forest (dollars)** | **0.26** | **$832** | **-$34** | 0.135 |

*Future months.* Train on the past, predict the next 12 months, averaged over five separate years:

| Model | R² ($) | MAE ($) | Bias ($) | R² (log) |
|---|---|---|---|---|
| Same month last year | 0.50 | $645 | +$88 | 0.124 |
| Random Forest (dollars) | 0.56 | $671 | +$81 | 0.185 |
| Random Forest (forecast) | 0.55 | $651 | -$175 | 0.333 |
| Random Forest (forecast, dollars) | 0.57 | $653 | +$133 | 0.177 |
| Gradient Boosting (exploratory) | **0.61** | **$618** | +$21 | 0.273 |

The forecast model (`coldhollow.forecast`) uses only inputs at least 12 months old, plus county, season and year. It only ties last year's number in dollars, and training it on dollars does not help. The exploratory model has the lowest average miss but beats last year's number in only three of five years. Several variants were tried on the same years, so small gaps are suggestive, not proof. Use the dollar-trained Random Forest for towns without history, and the forecast model beside last year's actual number for towns with it.

![Module 24 model comparison: R² in dollars and typical dollar error](images/module_24_model_comparison.png)

## Key findings

1. **Season is the biggest mover.** Mud season (Apr–May) sits about **74% below** the Vermont baseline town-month; foliage (Sep–Oct) sits about **135% above**; summer (Jun–Aug) about **98% above**. No other single feature comes close. This matches the four-season Vermont demand shape and tells investors the headline annual number is the wrong summary — monthly cash flow is seasonal by construction. See [`images/seasonality.png`](images/seasonality.png).
2. **County fixed effects matter a lot.** Chittenden +54%, Lamoille +37%, Bennington +43%, Addison +26% versus Grand Isle −57%, Franklin −55%, Essex −43%. Which half of the state a listing is in is already a reliable prior before any property-level detail. See [`images/correlation_heatmap.png`](images/correlation_heatmap.png).
3. **Supply has a modest effect.** All else equal, each doubling of active listings in a town-month goes with about **+11%** median revenue. On its own the link is weak (correlation 0.10 on log scales). See [`images/supply_vs_revenue.png`](images/supply_vs_revenue.png).
4. **STR share of housing stock is a story feature, not a predictor.** `str_share_2025` barely moves the Ridge coefficient once county and supply are in the model. "How saturated is this town with STRs" is less informative for revenue than "where in the state and what time of year."
5. **A small town in Vermont is noisy but sits in the right neighborhood.** Baseline MAE is **~$1,230/month** on that town's 105 town-months; MAPE is inflated by small numerators. The town-level data is lumpy because its median comes from about 8 active listings on average. A check against a real property's booking history would be the real validation; it has not been done. See [`images/small_town_actual_vs_predicted.png`](images/small_town_actual_vs_predicted.png).

## Limitations (what Module 20.1 does not solve)
- **VHFA aggregates to town × month, so there is no per-listing data.** Features that would matter for a specific property — property type, specific amenities, photo quality, exact lat/lon, review text — are not available at this granularity.
- **The dataset is Vermont-only.** The capstone's rural-STR thesis also covers the Adirondacks, northern NH, and western Maine, but Inside Airbnb does not cover those either, and VHFA is a Vermont agency.
- **The dataset ends September 2026.** Fall foliage 2026 is partial coverage.
- **A small town in Vermont is itself too small to train on.** A town-level median from a handful of listings is noisy; real validation needs the author's own booking history, which has not been done and would stay out of this repository.

## Next steps
Done since Module 20.1: ensemble models, OpenStreetMap features, Zillow home values, cash-on-cash ROI, whole-county and future-month tests, and the pro-forma calculator.

Still open:
- Test the exploratory absolute-error model on new months as VHFA publishes them.
- Re-run the ensembles on the enriched panel (Zillow + OpenStreetMap features).
- Test on comparable rural areas outside Vermont (Adirondacks, northern NH, western Maine), which needs new data.
- Monte Carlo simulation on rate, occupancy and cost uncertainty.
- Validation against a real booking history, kept out of this repository.
- Review sentiment, and a chatbot whose numbers all come from the models.

## Phase 2 enrichment: Zillow home values

The 20.1 notebook predicts STR *revenue* but can't speak to what a buyer actually cares about: **yield on purchase price**. Phase 2 adds Zillow Research city-level data.

**Data added**

| File | Rows | Source | Grain |
|---|---|---|---|
| `data/clean/zillow_vt_zhvi.csv` | 49,388 | Zillow ZHVI (all homes, smoothed, seasonally adjusted) | Vermont town × month, 246 towns, Mar 2000 – Nov 2026 |
| `data/clean/zillow_vt_zori.csv` | 200 | Zillow ZORI (observed rent index) | 10 larger VT towns × month |
| `data/clean/vhfa_zhvi_merged.csv` | 15,476 | VHFA × Zillow inner-join on (town, month) | Town × month with both median STR revenue and ZHVI (88% of VHFA town-months) |

`scripts/fetch_zillow.py` downloads the raw CSVs and writes the Vermont-only cleaned files; the raw files are gitignored (96 MB each, over GitHub's single-file limit).

**Preliminary gross-yield analysis**

Defining a simple screening metric — `gross_yield = 12 × median_monthly_revenue / ZHVI` — and averaging over 2025+ for towns with at least six months of overlap (172 eligible towns):

- **Vermont median gross STR yield: 6.1%**
- **90th percentile: 9.0%**
- **Top of the list — a small town in Vermont — 12.6% at a ZHVI of ~$233K, with mean 14 active listings and 43% occupancy.**

This small town is the author's own market. The merged dataset puts it at the **#1 highest-yielding rural STR micromarket in Vermont**, more than 2× the state median, which is direct, reproducible validation of the capstone's rural-opportunity thesis.

![Top 20 Vermont towns by gross STR yield, the case-study small town highlighted in red](images/top_yield_towns.png)

The scatter of ZHVI vs. estimated annual revenue shows the same pattern from another angle — most towns cluster along a diagonal, with this small Vermont town sitting above it (lower ZHVI than its revenue level would suggest) alongside similar small Addison / Lamoille / Essex / Windham towns.

![Vermont towns: typical home value vs. estimated per-listing STR revenue](images/zhvi_vs_revenue_yield.png)

**Caveats to state up front in the write-up:**
- This is a **gross yield, not cash-on-cash return.** Operating costs (property tax, lodging tax, cleaning, insurance), mortgage servicing, management fees, and vacancy on small-listing towns are not yet included — Phase 2 continues with those.
- `Median Revenue` is the median across active listings in that town-month. A specific property can earn above or below it depending on size, bedrooms, amenities, and photos — exactly the heterogeneity the Module 24 ensemble work and OSM amenity features are meant to capture.
- Small-town medians are noisy; the 12.6% figure for this small Vermont town averages 20 months of data but each month's reading has wide confidence intervals.

## Phase 2b: OpenStreetMap town-attraction features

Phase 2a confirmed a small town in Vermont sits at the top of Vermont yields but did not explain **why**. Phase 2b layers in town-level attraction features from OpenStreetMap and simple weekend-trip drive-time proxies.

**Data added**

| File | Rows | Source | Grain |
|---|---|---|---|
| `data/clean/vt_town_centroids.csv` | 255 | US Census 2020 Gazetteer (cousubs, state 50) | One row per VT town-level civil subdivision with lat/lon |
| `data/raw/osm/overpass_*.json` | — | OpenStreetMap via Overpass API | Raw OSM responses for ski resorts, named water bodies, trailheads/guideposts, Green Mountain NF |
| `data/clean/vt_town_features.csv` | 251 | derived | Per-town feature table |

`scripts/fetch_osm.py` is idempotent — it caches Overpass responses so re-running doesn't hammer the API. Pass `--refresh` to force a re-fetch.

**Features engineered per town**

| Feature | Meaning |
|---|---|
| `dist_ski_km`, `n_ski_25km` | Distance to nearest ski area, count within 25 km |
| `dist_lake_km`, `n_lakes_25km` | Distance to nearest named water body, count within 25 km |
| `n_trailheads_15km` | Trailheads / information guideposts within 15 km |
| `dist_boston_km`, `dist_nyc_km`, `dist_montreal_km` | Great-circle distance to the three major weekend-trip origin cities |

**What enrichment does to the model**

Rerunning the same Ridge pipeline on the ZHVI-matched 15,476-row subset, adding feature blocks one at a time:

| Feature set | RMSE (log) | R² (log) | MAE ($) | MAPE (%) |
|---|---|---|---|---|
| Baseline (20.1 features, no ZHVI, no OSM) | 0.792 | 0.232 | $858 | 136.4 |
| + Zillow `log_zhvi` | 0.784 | 0.248 | $845 | 129.8 |
| + OSM attractions only | 0.785 | 0.246 | $850 | 129.7 |
| **+ ZHVI + OSM (full enriched)** | **0.779** | **0.257** | **$840** | **126.0** |

![Phase 2 enrichment Ridge comparison](images/enriched_model_comparison.png)

**Top coefficients in the enriched model**

Seasonality still dominates (foliage +49.5%, mud season −43.9%, summer +44.9%). After that, the newly added features that actually survive regularization are the three **drive-time features to Boston, Montreal, and NYC** (each about −14% to −17% per standard deviation further out) and **`log_zhvi`** (+16%) — not the individual ski or lake counts. Individual amenity counts regularize toward zero, which is the honest signal that **it is the composite of being close to a major Northeast city** *and* **having a cluster of attractions** that drives revenue, not any single amenity on its own. That is the kind of non-linear interaction a Ridge model can't express — exactly the gap ensemble models in Module 24 are meant to close.

**Why this small town still looks great**

This small town's OSM features: 4.2 km to the nearest ski area, 3 ski areas within 25 km, 34 trailheads within 15 km, 229 km (≈3.5 hr) from Boston, 185 km (≈3 hr) from Montreal. Dense attractions, within weekend-trip range of two major cities, inside Green Mountain National Forest — a textbook rural-STR profile — paired with a ZHVI of only $233K. The combination is what makes its 12.6% gross yield reproducible rather than a fluke.

## Phase 2c: operating costs and cash-on-cash ROI

Phase 2a and 2b showed that a small town in Vermont sits at the top of Vermont gross yields and has a textbook rural-STR attraction profile. But a 12.6% **gross** yield ratio does not say whether the property actually cash-flows — that depends on property tax, mortgage servicing cost, and operating expenses. Phase 2c adds the cost side.

**Data added**

| File | Rows | Source | Grain |
|---|---|---|---|
| `data/clean/fred_mortgage_30y.csv` | 669 | FRED series `MORTGAGE30US` | Monthly-average 30-year fixed rate, 1971-04 → 2026-12 |
| `data/clean/vt_property_tax.csv` | 264 | VT Dept of Taxes: FY26 ed-rate XLSX + 2025 PVR supplemental | Per-town CLA, education rate (homestead + nonhomestead), municipal rate, total nonhomestead rate |
| `data/clean/vt_rooms_tax.csv` | 47 | VT Dept of Taxes Local Option Tax page (HTML tables) | VT towns with a 1% local-option rooms tax on top of the 9% state rate |
| `data/clean/vt_town_cash_flow.csv` | 172 | derived | Per-town pro-forma: ZHVI, annual revenue, property tax, mortgage, NOI, cap rate, cash-on-cash, DSCR |

`scripts/build_cash_flow.py` rebuilds the pro-forma table and chart. `scripts/fetch_operating_costs.py` runs all three pulls; outputs are cached under `data/raw/vt_tax/` and `data/raw/fred/`. Pass `--refresh` to re-download.

**Pro-forma assumptions (per-town, standard investment-property template)**

- **Purchase price** = 2025+ average Zillow ZHVI for the town
- **Down payment** = 20%; **mortgage** = 30-year fixed at the latest FRED monthly rate (7.22% as of Dec 2026)
- **Annual revenue** = 12 × 2025+ average VHFA median monthly revenue
- **Property tax** = ZHVI × CLA × town nonhomestead rate (education + municipal + local agreement). Vermont rates apply to assessed value, and CLA converts market value to assessed value
- **Operating expense** = 20% of annual revenue (management + cleaning + utilities + insurance + supplies), an industry mid-range estimate — a sensitivity here is in-scope for Module 24
- **NOI** = revenue − tax − opex; **cap rate** = NOI / ZHVI; **cash flow** = NOI − annual mortgage; **cash-on-cash ROI** = cash flow / down payment; **DSCR** = NOI / annual mortgage

**The headline**

![Cash-on-cash ranking](images/cash_on_cash_ranking.png)

This ranking is the **20% opex screening model**. At today's 7.22% mortgage rate, **only 7 of 171 analyzed VT towns produce positive cash-on-cash ROI** under that bucket, and only one small town in Vermont clears the 1.25 DSCR hurdle lenders typically require for investment property. Rutland is excluded because it has no matched tax rate. The 7:

| Rank | Town | ZHVI | Annual revenue | Cap rate | Cash-on-cash | DSCR | Local-option rooms tax |
|---|---|---|---|---|---|---|---|
| 1 | **A small town in VT** | **$233K** | **$29,326** | **8.3%** | **+8.9%** | **1.27** | **No** |
| 2 | Eden | $301K | $36,668 | 8.1% | +7.7% | 1.24 | No |
| 3 | Granville | $248K | $29,961 | 8.1% | +7.7% | 1.23 | No |
| 4 | Troy | $302K | $34,757 | 7.8% | +6.2% | 1.19 | No |
| 5 | Whitingham | $329K | $36,808 | 7.1% | +2.7% | 1.08 | No |
| 6 | Belvidere | $331K | $33,713 | 6.6% | +0.4% | 1.01 | No |
| 7 | Ludlow | $580K | $57,914 | 6.5% | +0.0% | 1.00 | Yes |

This small town's full pro-forma: $233K purchase → $47K down → $29K annual revenue → $4K property tax → $6K opex → $19K NOI → $15K mortgage → **$4,142 annual cash flow on a $47K down payment = 8.9% cash-on-cash**.

**Correction (December 2026).** An earlier version applied Vermont's tax rates to full market value instead of assessed value. That overstated property tax in most towns and reported 5 of 172 towns as cash-flow positive, with this small Vermont town at #4.

**Sensitivity to operating costs**

The 20% result depends heavily on the blended operating-cost assumption:

| Operating costs (% of revenue) | Cash-flow-positive towns |
|---|---|
| 20% | 7 |
| 25% | 4 |
| 30% | 4 |
| 35% or more | 0 |

**Itemized opex stack (Module 25 / calculator defaults)**

The screening model’s 20% bucket is a single line. The v0 engine and calculator split costs into insurance, utilities, cleaning, maintenance reserve, and the rest. At those defaults, town-median revenue, 40% occupancy, 25% down, and a 7.2% 30-year loan:

- **0 of 171 towns cash-flow**
- This small town at its ZHVI (~$233K): opex **$17,360** (about **59% of revenue**), cash flow **−$6,372**, cash-on-cash **−10.9%**, DSCR **0.55**
- Cleaning at 25% of revenue already exceeds the old 20% bucket before insurance, utilities, or the maintenance reserve

A well-run listing above the town median can still work; the town-median + itemized-cost case does not. Use the 20% table as a cheap screen, and the itemized stack before treating a town as cash-flow positive.

**The story shift**

Phase 2a's finding that a small town in Vermont has the #1 gross yield in Vermont is still true. Under the 20% screen, that small town also ranks first after costs. Under the itemized stack, even this small town loses money at town-median revenue. Once today's mortgage cost is counted, most of Vermont's high-gross-yield towns lose money every year. Ludlow (Okemo ski town) only breaks even on the 20% screen, because the mortgage on its $580K home price ($37.9K/yr) uses up its entire NOI. The bar is not "find a high-yield town" but **"find a town where income after costs exceeds the debt service on today's price."**

For a buyer with an existing low-rate mortgage, or paying cash, or operating well above the median occupancy, the picture is more favorable than either town-median pro-forma.

## Repository structure
```
├── README.md                      (this file)
├── pyproject.toml                 (installable `coldhollow` package)
├── requirements.txt
├── coldhollow/                    (importable package)
│   ├── data.py                    (loaders: panel, ZHVI, OSM, FRED, VT tax, cash flow)
│   ├── features.py                (season bin, log transforms, housing-stock merge)
│   ├── models.py                  (Ridge pipeline, grid-search, metrics reporter)
│   ├── ensembles.py               (RandomForest, GradientBoosting, whole-county holdout)
│   ├── forecast.py                (year-ahead forecast for towns with history)
│   ├── proforma.py                (per-property cash-flow engine)
│   └── calculator.py              (connects the web calculator to the engine)
├── notebooks/
│   ├── capstone_eda.ipynb         (Module 20.1 EDA + baseline Ridge)
│   ├── module_24_ensembles.ipynb  (Module 24: RF / GBM vs Ridge, model checks)
│   └── 25_proforma_v0.ipynb       (pro-forma engine and price x rate sweep)
├── scripts/
│   ├── fetch_zillow.py            (Phase 2a: Zillow ZHVI+ZORI download + VT filter)
│   ├── fetch_osm.py               (Phase 2b: Overpass API + per-town feature engineering)
│   ├── fetch_operating_costs.py   (Phase 2c: FRED mortgage + VT property tax + VT rooms tax)
│   ├── fetch_vt_properties.py     (statewide assessments and last sales; output gitignored)
│   ├── build_cash_flow.py         (Phase 2c: per-town pro-forma + ranking chart)
│   ├── build_calculator_towns.py  (town data for the calculator)
│   ├── run_model_checks.py        (tuning, unseen-county and future-month tests)
│   ├── serve_calculator.py        (runs the calculator locally)
│   └── serve_local.py             (same, filled from a private local file)
├── tests/                         (pytest)
├── web/calculator/                (calculator page and town data)
├── data/
│   ├── raw/                       (VHFA .twbx, Zillow raw CSVs, OSM JSON, VT tax XLSX — bulky CSVs gitignored)
│   └── clean/                     (CSVs the loaders read)
└── images/                        (PNGs the notebooks write, referenced above)
```

## How to reproduce
```bash
pip install -e .                           # installs the `coldhollow` package
pip install -r requirements.txt            # notebook/plotting extras
pip install -e ".[dev]"                    # pytest

pytest                                     # mortgage, CLA tax, Phase 2c, town lists
python scripts/run_model_checks.py         # tuning, unseen-county and future-month tests (~8 min)
python scripts/build_calculator_towns.py   # rewrite both calculator town JSON files
python scripts/serve_calculator.py         # http://127.0.0.1:8765 — cash flow plus town housing and map context; no impact score

jupyter notebook notebooks/capstone_eda.ipynb
jupyter notebook notebooks/module_24_ensembles.ipynb
```
The notebooks read only files from `data/clean/`, so the Tableau workbook does not need to be redownloaded. If `data/clean/` is empty, re-extract from `data/raw/str_snapshot.twbx` using the `tableauhyperapi` package (one-time setup, documented at the top of the Module 20.1 notebook).

The Module 24 notebook is intentionally thin — the models live in `coldhollow/`, and the notebook is mostly API calls, plots, saved check results, and the narrative:

```python
import coldhollow as ch

df = ch.features.build_training_frame()
X_train, X_test, y_train, y_test = ch.models.split_xy(df)
baseline_table, _ = ch.models.baseline_table(X_train, X_test, y_train, y_test)
ensemble_table, fitted = ch.ensembles.compare_ensembles(X_train, X_test, y_train, y_test)
loco = ch.ensembles.leave_one_county_out(df, ch.ensembles.random_forest_pipeline, n_splits=5)
```
