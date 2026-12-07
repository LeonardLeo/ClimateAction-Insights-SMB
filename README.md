# ClimateAction Insights for SMBs

**An evidence-led workspace for deciding which carbon-reduction initiatives deserve a closer look.**

Small businesses often have to balance competing priorities: reducing emissions, controlling capital expenditure and protecting financial performance. ClimateAction Insights brings those considerations together in one local analytical workspace. It uses historical company and initiative records to compare plausible alternatives, explain the ranking and show how widely recorded outcomes vary.

The project combines a Python evidence engine, a responsive Flask application and complementary Power BI visual analytics. Its core purpose is initiative screening; an individual business case still requires site-specific information, supplier quotations and engineering assessment.

![Initiative workspace — illustrative demo](docs/screenshots/workspace.jpg)

*Actual browser screenshot using the bundled illustrative dataset. The figures in this screenshot are invented; the separate evaluation below uses the original analytical dataset.*

## Explore the application

Use Python 3.11 in a virtual environment:

```bash
python -m pip install -r requirements-validation.txt
python climate_app.py --demo
```

Open **http://127.0.0.1:8060/workspace**. The demo includes 42 fictional company profiles and nine initiative types, and does not require the original dataset.

For an authorised local copy of the original Parquet file:

```bash
python climate_app.py --data /path/to/company_initiatives.parquet
```

The local server binds to loopback. It does not upload records to a remote service. Profile inputs travel in local GET requests and may remain in browser history or server logs; do not enter confidential identifiers or expose this development server publicly.

## From business profile to decision

1. **Define the peer group.** Select industry, geography, employee count and emissions.
2. **Set priorities.** Balance carbon, financial outcomes and lower capital cost, or emphasise one of the three. Set a capital budget and minimum evidence support if required.
3. **Screen opportunities.** Inspect the interactive investment-versus-carbon map, then search and sort the complete eligible initiative list in six-row pages. Budget screening uses recorded median capital costs; it does not change the relative ranks.
4. **Compare alternatives.** Shortlist two or three initiatives directly from the map, or select them from any eligible result page. Examine weighted medians, the middle 50% of historical observations, negative financial outcome frequency, effective support and Pareto status.
5. **Interpret the trade-offs.** The priority score is explained through its component percentile ranks. A trade-off frontier marks initiatives not simultaneously dominated on the three outcome medians.

![Side-by-side comparison with historical ranges](docs/screenshots/comparison.jpg)

[Initiative directory](docs/screenshots/directory.jpg) · [Mobile opportunity map](docs/screenshots/mobile.jpg) · [Mobile comparison](docs/screenshots/mobile-comparison.jpg)

## Evidence engine

The original Parquet contains 580,705 initiative observations associated with 27,905 company IDs. Each industry/geography cohort is preaggregated to one company profile and one outcome summary per company and initiative. Multiple rows for the same company do not increase its contribution count. All three reported outcomes for an initiative use the same complete contributor set; the contributor sets may differ between initiatives.

Similarity weights are calculated from absolute differences in log-transformed employee count and emissions. The weighted empirical distribution gives the median and 25th–75th percentiles. Effective weighted support is calculated as (sum of weights)² / sum of squared weights. An initiative requires at least five jointly complete contributors and effective support of at least three; users can raise the count requirement.

The default priority weights are 40% carbon, 40% financial and 20% lower capital. Carbon-first, financial-first and capital-first presets use different declared weights. Percentile ranks are calculated across all eligible alternatives before budget screening. The result is a relative screening score, not a predicted probability or an optimised investment return.

## Does similarity weighting help?

The [original-data retrospective diagnostic](https://github.com/LeonardLeo/ClimateAction-Insights-SMB/actions/runs/47841222622) samples eight cohorts from each of three size bands and up to five companies per cohort. Each selected company is withheld from the peer calculations. The weighted and unweighted comparators use the same inverse empirical-CDF median convention, and error is first averaged within company before averaging across companies.

The evaluation covered **24 cohorts, 120 distinct held-out companies and 2,437 matched company–initiative outcomes**.

| Outcome | Unweighted MAE | Weighted MAE | Relative reduction |
| --- | ---: | ---: | ---: |
| Carbon savings (tCO₂e) | 583.78 | 475.79 | 18.5% |
| Financial savings (£) | 71,837.40 | 61,082.95 | 15.0% |
| Capital expenditure (£) | 464,268.71 | 394,327.15 | 15.1% |

![Relative error reduction by cohort size](docs/evaluation/similarity-weighting.svg)

Matching companies by size and emissions helped most in smaller peer groups. Across the full evaluation, error fell by 15–19%, although the remaining errors are substantial. Resampling the held-out companies supported this direction of improvement; it does not establish performance on a new dataset. Changing the decision priority changed the leading initiative in 17 of 24 scenarios. A £10,000 median-cost screen retained between 3 and 23 alternatives.

For carbon, financial savings and capital cost, respectively, 67.5%, 69.7% and 86.2% of the held-out outcomes fell within the historical middle-50% range. Repeated or discrete values can make these percentages higher. The ranges describe past observations, not guaranteed future outcomes. The aggregate [recorded report](docs/evaluation/decision-audit.json) includes cohort-size breakdowns and the bootstrap estimates.

### Regression investigation

A separate company-disjoint regression experiment compares a median baseline, a regularised profile/initiative model and numeric gradient boosting. Its evaluation partition contains 115,823 observations from 5,581 companies, with no company overlap with training.

| Model | Carbon R² | Carbon MAE (tCO₂e) | Financial R² | Financial MAE (£) |
| --- | ---: | ---: | ---: | ---: |
| Median baseline | -0.0605 | 480.35 | -0.0157 | 57,264.13 |
| Ridge, profile and initiative descriptors | 0.3700 | 492.95 | 0.3146 | 56,401.00 |
| Numeric gradient boosting | 0.2308 | 601.30 | 0.0486 | 69,028.75 |

![Company-disjoint model comparison](docs/model-comparison.svg)

The ridge model explains more variance but does not improve carbon MAE against the median. These experiments do not establish accurate prospective company-specific forecasts; the workspace uses historical peer evidence rather than displaying model-generated savings promises.

## Reproduce and validate

```bash
python -m unittest -v test_climate_validation test_climate_app test_decision_engine test_workspace
python climate_validation.py
python decision_audit.py
python render_decision_report.py
python package_app.py
python verify_package.py
```

The two original-data audit scripts require the original Parquet at `data/company_initiatives.parquet`. They generate aggregate reports without exporting individual company records. The evaluation SVG can also be regenerated from the retained aggregate report:

```bash
python render_decision_report.py --input docs/evaluation/decision-audit.json
python render_regression_report.py
python -m unittest -v test_figures
```

Browser validation uses Chromium and Playwright. Tests cover interactive point inspection, keyboard selection, map shortlisting, directory search and pagination, cross-page comparison, budget filtering, responsive layouts, error states and standalone package execution. The [validation results](https://github.com/LeonardLeo/ClimateAction-Insights-SMB/actions/runs/47848823657) include 24 automated tests and four automated accessibility checks.

## Repository structure

| File | Responsibility |
| --- | --- |
| `climate_app.py` / `workspace.py` | Local Flask application and decision workflow |
| `decision_engine.py` | Cohort aggregation, similarity, evidence support, quartiles and ranking |
| `demo_data.py` | Deterministic fictional dataset |
| `climate_validation.py` | Data validation and company-disjoint regression |
| `decision_audit.py` | Retrospective company-balanced diagnostic |
| `render_decision_report.py` | Reproducible aggregate SVG |
| `templates/`, `static/` | Responsive interface |
| `docs/` | Screenshots and aggregate evaluation evidence |

The [Power BI dashboard](https://app.powerbi.com/view?r=eyJrIjoiZGYxMThkYmEtOWY4NS00NWEyLWJjM2EtM2NhN2Y1YzJjZDNlIiwidCI6IjY2NjYxMWFjLTE1NjktNDhjYy1iYjg5LWY2MjZkY2JmMjkxMSJ9&embedImagePlaceholder=true&pageName=0de1aa8aaa5d2237e1bb) and original `smb_data_analysis/dashboard.pbix` provide complementary exploratory visual analytics. They are retained separately from the Python application.

## Scope and data considerations

Historical records are not a guarantee of savings or proof of causal impact. The source does not establish a uniform time basis for financial savings; no annualised return or payback period is inferred. Negative savings are retained. The cohort approach does not guarantee that businesses are representative of the wider SMB population, and five-company suppression alone is not an anonymity guarantee. Original data provenance and redistribution rights need to be verified independently. The code-only package excludes the original data, existing saved models and PBIX. Power BI is a separate exploratory report; the Python application is independently executable.
