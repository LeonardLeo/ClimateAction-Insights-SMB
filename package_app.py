"""Create a code-only local application package, excluding company data."""
from pathlib import Path
import zipfile
root=Path(__file__).resolve().parent
out=root/"results-validation"
out.mkdir(exist_ok=True)
files=["climate_app.py","climate_validation.py","decision_engine.py","demo_data.py","decision_audit.py","render_decision_report.py","render_regression_report.py","test_figures.py","verify_package.py","workspace.py","test_decision_engine.py","test_workspace.py","templates/workspace.html","static/workspace.css","static/workspace.js","README.md","requirements-validation.txt","test_climate_app.py","test_climate_validation.py","templates/climate.html","static/climate.css","package_app.py"]
files += [str(p.relative_to(root)) for p in sorted((root/"docs"/"screenshots").glob("*.jpg"))]
files += [p for p in ["docs/evaluation/decision-audit.json","docs/evaluation/regression-summary.json","docs/evaluation/similarity-weighting.svg","docs/model-comparison.svg"] if (root/p).is_file()]
with zipfile.ZipFile(out/"ClimateAction-Insights-Local-Explorer.zip","w",zipfile.ZIP_DEFLATED) as z:
    for path in files:z.write(root/path,path)
with zipfile.ZipFile(out/"ClimateAction-Insights-Local-Explorer.zip") as z:
    assert z.testzip() is None
    assert set(z.namelist())==set(files)
print("Application source package verified; original Parquet excluded.")
