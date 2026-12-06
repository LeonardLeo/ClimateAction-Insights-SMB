"""Aggregate peer evidence and evaluate savings models with company-disjoint splits."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/"data/company_initiatives.parquet"
GROUP="company_id"
COHORT=["industry_name","geography_name"]
NUMERIC=["employees","turnover","emissions_t_CO2e"]
CATEGORY=COHORT+["initiative_name","initiative_implementation_difficulty","initiative_operation_difficulty"]
CARBON="initiative_carbon_savings_t_CO2e"
FINANCIAL="initiative_financial_savings_GBP"
CAPEX="initiative_capex_GBP"
TARGETS=[CARBON,FINANCIAL]
REQUIRED=[GROUP,*NUMERIC,*CATEGORY,*TARGETS,CAPEX]


def load_frame(path=SOURCE):
    source=pd.read_parquet(path)
    missing=set(REQUIRED)-set(source.columns)
    if missing:raise ValueError(f"Required columns missing: {sorted(missing)}")
    frame=source[REQUIRED].copy()
    for col in NUMERIC+TARGETS+[CAPEX]:
        frame[col]=pd.to_numeric(frame[col],errors="coerce").replace([np.inf,-np.inf],np.nan)
    for col in CATEGORY:
        frame[col]=frame[col].astype("string").str.strip().replace("",pd.NA)
    for col in NUMERIC:
        frame.loc[frame[col].lt(0),col]=np.nan
    return frame


def quality(frame):
    known=frame.dropna(subset=[GROUP])
    return {"rows":int(len(frame)),"known_company_ids":int(known[GROUP].nunique()),
            "missing_company_id_rows":int(frame[GROUP].isna().sum()),
            "exact_duplicates_selected_columns":int(frame.duplicated().sum()),
            "missing":{c:int(frame[c].isna().sum()) for c in REQUIRED},
            "negative_outcomes":{c:int(frame[c].lt(0).sum()) for c in TARGETS+[CAPEX]}}


def weighted_median(values,weights):
    values=np.asarray(values,dtype=float)
    weights=np.asarray(weights,dtype=float)
    valid=np.isfinite(values)&np.isfinite(weights)&(weights>0)
    if not valid.any():return float("nan")
    values,weights=values[valid],weights[valid]
    ix=np.argsort(values,kind="stable")
    values,weights=values[ix],weights[ix]
    return float(values[np.searchsorted(np.cumsum(weights),weights.sum()/2,side="left")])


def peer_evidence(frame,industry,geography,employees,emissions,min_companies=5,top_n=5):
    """Return only aggregate evidence, with one contribution per company/initiative."""
    if min_companies<5 or not 1<=top_n<=20:
        raise ValueError("Use at least five contributing companies and 1–20 results.")
    if not np.isfinite([employees,emissions]).all() or min(employees,emissions)<0:
        raise ValueError("Company profile size and emissions must be finite and nonnegative.")
    peers=frame.loc[frame.industry_name.eq(industry)&frame.geography_name.eq(geography)].dropna(subset=[GROUP,"initiative_name"])
    if peers[GROUP].nunique()<min_companies:return []
    values=["employees","emissions_t_CO2e",CARBON,FINANCIAL,CAPEX]
    # A company with multiple records for an initiative contributes one median.
    per_company=peers.groupby([GROUP,"initiative_name"],observed=True)[values].median().reset_index()
    size=np.log1p(per_company.employees)-np.log1p(employees)
    emission=np.log1p(per_company.emissions_t_CO2e)-np.log1p(emissions)
    per_company["weight"]=1/(1+size.abs()+emission.abs())
    # Missing matching features receive no similarity weight; do not invent profile values.
    rows=[]
    for name,g in per_company.groupby("initiative_name",observed=True):
        eligible=g.loc[g.weight.notna()]
        if len(eligible)<min_companies:continue
        support={c:int(eligible[c].notna().sum()) for c in TARGETS+[CAPEX]}
        if min(support.values())<min_companies:continue
        medians={c:weighted_median(eligible[c],eligible.weight) for c in TARGETS+[CAPEX]}
        rows.append({"initiative":str(name),"support_companies":len(eligible),
                     "carbon_support":support[CARBON],"financial_support":support[FINANCIAL],
                     "capex_support":support[CAPEX],"peer_carbon_median":medians[CARBON],
                     "peer_financial_median":medians[FINANCIAL],"peer_capex_median":medians[CAPEX]})
    if not rows:return []
    result=pd.DataFrame(rows)
    # Prioritisation is explicit and relative to the eligible cohort, not a causal forecast.
    result["relative_score"]=(.4*result.peer_carbon_median.rank(pct=True)+
                              .4*result.peer_financial_median.rank(pct=True)+
                              .2*(-result.peer_capex_median).rank(pct=True))
    return result.sort_values(["relative_score","support_companies","initiative"],ascending=[False,False,True]).head(top_n).to_dict("records")


def grouped_indices(groups):
    train,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(np.zeros(len(groups)),groups=groups))
    assert not set(groups.iloc[train])&set(groups.iloc[test])
    return train,test


def regression(frame,target):
    if target not in TARGETS:raise ValueError("Unexpected target")
    data=frame.dropna(subset=[GROUP,target]).copy()
    tr,te=grouped_indices(data[GROUP].reset_index(drop=True))
    # Only declared profile and initiative descriptors; no savings, ROI, payback or other target-derived fields.
    X=data[NUMERIC+CATEGORY].copy()
    for col in CATEGORY:X[col]=X[col].astype(object).where(X[col].notna(),"Unknown")
    y=data[target].to_numpy(dtype=float)
    transforms=ColumnTransformer([
        ("numeric",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),NUMERIC),
        ("categories",OneHotEncoder(handle_unknown="infrequent_if_exist",min_frequency=20),CATEGORY)])
    models={"median_baseline":(DummyRegressor(strategy="median"),NUMERIC),
            "ridge_profile_and_initiative":(make_pipeline(transforms,Ridge(alpha=10,solver="lsqr")),NUMERIC+CATEGORY),
            "numeric_gradient_boosting":(make_pipeline(SimpleImputer(strategy="median"),
                HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=50,random_state=42)),NUMERIC)}
    report={}
    for name,(model,cols) in models.items():
        model.fit(X.iloc[tr][cols],y[tr])
        p=model.predict(X.iloc[te][cols])
        report[name]={"r2":float(r2_score(y[te],p)),"mae":float(mean_absolute_error(y[te],p)),
                      "rmse":float(np.sqrt(mean_squared_error(y[te],p)))}
    return {"train_rows":len(tr),"test_rows":len(te),"train_companies":int(data.iloc[tr][GROUP].nunique()),
            "test_companies":int(data.iloc[te][GROUP].nunique()),"company_overlap":0,"models":report}


def run(path=SOURCE,out=ROOT/"results-validation"):
    frame=load_frame(path)
    report={"source_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"quality":quality(frame),
            "regression":{target:regression(frame,target) for target in TARGETS}}
    available=frame.dropna(subset=[GROUP,*COHORT,"employees","emissions_t_CO2e"])
    cohorts=available.groupby(COHORT,observed=True)[GROUP].nunique().sort_values(ascending=False)
    for (industry,geography),count in cohorts.head(10).items():
        peers=available.loc[available.industry_name.eq(industry)&available.geography_name.eq(geography)]
        profile=peers.groupby(GROUP)[["employees","emissions_t_CO2e"]].median().median()
        evidence=peer_evidence(frame,industry,geography,float(profile.employees),float(profile.emissions_t_CO2e))
        if evidence:
            report["aggregate_example"]={"industry":str(industry),"geography":str(geography),
                    "cohort_company_count":int(count),"initiatives":evidence}
            break
    out.mkdir(parents=True,exist_ok=True)
    (out/"validation.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return report


if __name__=="__main__":print(json.dumps(run(),indent=2,allow_nan=False))
