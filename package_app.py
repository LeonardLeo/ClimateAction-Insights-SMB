"""Create a code-only local application package, excluding company data."""
from pathlib import Path
import zipfile
root=Path(__file__).resolve().parent
out=root/"results-validation"
out.mkdir(exist_ok=True)
files=["climate_app.py","climate_validation.py","decision_engine.py","demo_data.py","decision_audit.py","render_decision_report.py","verify_package.py","workspace.py","test_decision_engine.py","test_workspace.py","templates/workspace.html","static/workspace.css","README.md","ABOUT.md","requirements-validation.txt","test_climate_app.py","test_climate_validation.py","templates/climate.html","static/climate.css","package_app.py"]
with zipfile.ZipFile(out/"ClimateAction-Insights-Local-Explorer.zip","w",zipfile.ZIP_DEFLATED) as z:
    for path in files:z.write(root/path,path)
with zipfile.ZipFile(out/"ClimateAction-Insights-Local-Explorer.zip") as z:
    assert z.testzip() is None
    assert set(z.namelist())==set(files)
print("Application source package verified; original Parquet excluded.")
