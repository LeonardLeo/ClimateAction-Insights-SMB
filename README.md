# ClimateAction Insights for SMBs

A data analytics and decision-support project for exploring carbon-reduction initiatives, company characteristics and recorded financial and carbon savings. The original work includes exploratory analysis, regression models, a Power BI dashboard and a prototype recommendation workflow.

## Explore the existing dashboard

[Power BI dashboard](https://app.powerbi.com/view?r=eyJrIjoiZGYxMThkYmEtOWY4NS00NWEyLWJjM2EtM2NhN2Y1YzJjZDNlIiwidCI6IjY2NjYxMWFjLTE1NjktNDhjYy1iYjg5LWY2MjZkY2JmMjkxMSJ9&embedImagePlaceholder=true&pageName=0de1aa8aaa5d2237e1bb). The local Power BI file is `smb_data_analysis/dashboard.pbix`. The archived exploratory charts are in `eda/` and `product/figure/`.

![Original initiative category overview](product/figure/initiative_categories_overview.png)

## Validating the Python workflow

The new `climate_validation.py` reads the original `data/company_initiatives.parquet` directly rather than relying on precomputed intermediate datasets. It validates the expected schema, records missing data and negative outcomes, and separates the exploratory recommendation procedure from model evaluation.

For each savings target, the model comparison splits by company identifier, not by individual initiative row, preventing a company's records from appearing in both training and evaluation partitions. The predictors are restricted to declared profile and initiative descriptors; the other savings target, return-on-investment measures and payback calculations are excluded. A median baseline, regularised linear model with categorical encoding and a numeric gradient boosting model are evaluated on the same company-disjoint split for each target.

The aggregate peer-evidence function compares initiatives within a selected industry/geography cohort. Repeated records from one company are reduced to one contribution per initiative. Similarity weights vary with each company's size and emissions rather than applying a constant multiplier to the whole cohort. Results with fewer than five contributing companies per reported outcome are suppressed. The ranking uses relative carbon (40%), financial (40%) and capital expenditure (20%) percentile scores; the weights are explicit design choices, not learned optimal weights.

## Local decision-support application

Launch `python climate_app.py` after installing the validation dependencies, then open http://127.0.0.1:8060. Select an industry, geography, company size and emissions profile to compare eligible initiatives. The local application reports historical weighted peer medians, contributing-company counts and the explicit relative ranking. It does not expose raw company records or send input to an external service. It is not intended for public hosting with the underlying dataset.

The [browser verification](https://github.com/LeonardLeo/ClimateAction-Insights-SMB/actions/runs/47708136679) passed six automated tests and exercised the original-data company-profile form at desktop and mobile widths. The selected information and communication cohort in the City of London contained 310 company IDs; the example returned five supported initiatives. The screenshot evidence is included with the workflow artifacts.

A code-only application ZIP can be built using `python package_app.py`. Run the extracted application with `python climate_app.py --data /path/to/company_initiatives.parquet`. The package intentionally does not redistribute the original company data, Power BI files or historical saved models.

## Run

```bash
python -m pip install -r requirements-validation.txt
python -m unittest -v test_climate_validation test_climate_app
python climate_validation.py
```

The new audit and evaluation report is saved as `results-validation/validation.json`. No company identifiers or individual company records are exported by the new validation script. The original source scripts and historical trained models remain in their existing folders.

## Verified results

The original Parquet source contains 580,705 initiative records from 27,905 distinct company IDs. None of the selected analytical columns were missing after validation; 74,385 records had negative financial savings, which were retained. The company-disjoint split covered 464,882 training rows from 22,324 companies and 115,823 evaluation rows from 5,581 companies, with no company overlap.

| Model | Carbon R² | Carbon MAE (tCO₂e) | Financial R² | Financial MAE (£) |
| --- | ---: | ---: | ---: | ---: |
| Median baseline | −0.0605 | 480.35 | −0.0157 | 57,264.13 |
| Ridge, profile and initiative descriptors | 0.3700 | 492.95 | 0.3146 | 56,401.00 |
| Numeric gradient boosting | 0.2308 | 601.30 | 0.0486 | 69,028.75 |

![Company-disjoint regression comparison](docs/model-comparison.svg)

The ridge specification explains more variance than the alternatives, but its carbon MAE is worse than the median baseline. The evaluation therefore does not support presenting the model as a generally reliable company-specific savings forecast. The company-disjoint partition is internal to the existing corpus, not an external dataset.

The [recorded validation](https://github.com/LeonardLeo/ClimateAction-Insights-SMB/actions/runs/47703473599) passed four automated tests and returned a five-initiative aggregate example from a cohort of 310 companies. Each reported outcome met the minimum support rule; no company identifier or individual record is included in the exported report.

## Interpretation

Recorded savings are historical dataset outcomes. Aggregate peer evidence is not a guarantee of savings for another company, nor is a regression estimate a causal impact assessment. The time basis of the recorded savings fields has not been independently established, so the updated analysis reports the units present in the source rather than assuming annual savings or monthly payback. The availability of each descriptor before an initiative is undertaken also needs to be verified for a prospective deployment.

The original public Power BI dashboard is retained; it has not been freshly evaluated in Power BI Desktop as part of the new Python workflow. The raw data provenance and redistribution terms should be reviewed before publishing further copies.
