"""Evaluate matched historical outcomes, stratified by cohort size.

No raw rows or identifiers are emitted. The bootstrap is exploratory and
resamples companies, not individual initiative records.
"""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import pandas as pd
from climate_validation import load_frame,SOURCE,GROUP
from decision_engine import EvidenceIndex,Profile,OUTCOMES,PRESETS

STRATA={"small":(5,24),"medium":(25,99),"large":(100,float("inf"))}
NAMES=["carbon","financial","capital"]

def sample_cohorts(ix):
    rng=np.random.default_rng(42)
    chosen=[]
    for label,(lo,hi) in STRATA.items():
        keys=sorted(k for k,n in ix.cohorts.items() if lo<=n<=hi)
        for idx in sorted(rng.choice(len(keys),size=min(8,len(keys)),replace=False)) if keys else []:
            chosen.append((label,keys[idx]))
    return chosen

def summarize(records):
    if not records:return {"matched_outcomes":0,"companies":0}
    f=pd.DataFrame(records)
    report={"matched_outcomes":len(f),"companies":int(f.company.nunique())}
    rng=np.random.default_rng(42)
    for key in NAMES:
        cols=[key+"_weighted",key+"_unweighted"]
        company=f.groupby("company")[cols].mean().to_numpy()
        dif=company[:,0]-company[:,1]
        draws=rng.choice(dif,size=(1000,len(dif)),replace=True).mean(axis=1)
        report[key]={"company_balanced_weighted_mae":float(company[:,0].mean()),
                     "company_balanced_unweighted_mae":float(company[:,1].mean()),
                     "weighted_minus_unweighted_mae":float(dif.mean()),
                     "bootstrap_difference_95_percentile":[float(x) for x in np.quantile(draws,[.025,.975])],
                     "historical_iqr_containment":float(f[key+"_inside"].mean())}
    return report

def run():
    start=perf_counter();ix=EvidenceIndex(load_frame(SOURCE));build=perf_counter()-start
    cases=[];records=[];attempted=0;held=set()
    for stratum,(industry,geo) in sample_cohorts(ix):
        pp=ix.profiles.loc[ix.profiles.industry_name.eq(industry)&ix.profiles.geography_name.eq(geo)].dropna(subset=["employees","emissions_t_CO2e"])
        pp=pp.loc[pp.employees.between(1,1e7)&pp.emissions_t_CO2e.between(0,1e12)]
        if len(pp)<5:continue
        e=float(pp.employees.median());c=float(pp.emissions_t_CO2e.median())
        start=perf_counter();baseline=ix.compare(Profile(industry,geo,e,c));elapsed=perf_counter()-start
        ranks={priority:ix.compare(Profile(industry,geo,e,c,priority=priority)) for priority in PRESETS}
        bounded=ix.compare(Profile(industry,geo,e,c,budget=10000))
        before={r["initiative"]:r["rank"] for r in baseline["rows"]}
        assert all(r["capital"]["median"]<=10000 and r["rank"]==before[r["initiative"]] for r in bounded["rows"])
        cases.append({"stratum":stratum,"cohort_companies":baseline["cohort_companies"],"eligible":baseline["eligible_initiatives"],
                      "suppressed":baseline["suppressed"],"within_budget":len(bounded["rows"]),
                      "priority_changes_top":len({r["rows"][0]["initiative"] for r in ranks.values() if r["rows"]})>1,"seconds":round(elapsed,4)})
        o=ix.outcomes.loc[ix.outcomes.industry_name.eq(industry)&ix.outcomes.geography_name.eq(geo)]
        for _,company in pp.sample(n=min(5,len(pp)),random_state=42).iterrows():
            cid=company[GROUP];attempted+=1;held.add(cid)
            result=ix.compare(Profile(industry,geo,float(company.employees),float(company.emissions_t_CO2e)),exclude_company=cid)
            actual=o.loc[o[GROUP].eq(cid)].dropna(subset=OUTCOMES).set_index("initiative_name")
            for r in result["rows"]:
                if r["initiative"] not in actual.index:continue
                row=actual.loc[r["initiative"]];record={"company":cid,"stratum":stratum}
                for key,col in zip(NAMES,OUTCOMES):
                    value=float(row[col]);m=r[key]
                    record[key+"_weighted"]=abs(value-m["median"])
                    record[key+"_unweighted"]=abs(value-m["unweighted_median"])
                    record[key+"_inside"]=m["q1"]<=value<=m["q3"]
                records.append(record)
    assert cases and records
    report={"index_build_seconds":round(build,3),"cohort_cases":cases,"held_company_attempts":attempted,
            "unique_held_companies":len(held),"overall":summarize(records),
            "by_cohort_size":{k:summarize([r for r in records if r["stratum"]==k]) for k in STRATA},
            "interpretation":"Exploratory retrospective diagnostic; company-balanced errors on matched outcomes only. Weighted and unweighted medians use the same inverse empirical CDF. Bootstrap intervals describe sampled-company variation, not external generalisation. IQR containment is descriptive, not calibrated predictive coverage."}
    out=Path("results-validation");out.mkdir(exist_ok=True)
    (out/"decision-audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":run()
