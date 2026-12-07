"""Exercise the decision engine against the original data; emit aggregates only."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from climate_validation import load_frame, SOURCE, GROUP

from decision_engine import EvidenceIndex, Profile, OUTCOMES, PRESETS

def run():
    start=perf_counter()
    ix=EvidenceIndex(load_frame(SOURCE))
    build=perf_counter()-start
    cases=[];errors={k:{"weighted":[],"unweighted":[]} for k in ["carbon","financial","capital"]}
    # Prespecified deterministic sample of the largest eligible cohorts.
    # Hold out each selected company in full; no identifiers or row data are exported.
    cohorts=sorted(ix.cohorts,key=lambda k:(-ix.cohorts[k],k))[:8]
    for industry,geo in cohorts:
        pp=ix.profiles.loc[ix.profiles.industry_name.eq(industry)&ix.profiles.geography_name.eq(geo)].dropna(subset=["employees","emissions_t_CO2e"])
        pp=pp.loc[pp.employees.between(1,1e7)&pp.emissions_t_CO2e.between(0,1e12)]
        if len(pp)<8:continue
        # Fixed representative profile plus different priorities and a budget restriction.
        e=float(pp.employees.median());c=float(pp.emissions_t_CO2e.median())
        p=Profile(industry,geo,e,c)
        start=perf_counter();baseline=ix.compare(p);elapsed=perf_counter()-start
        ranks={priority:ix.compare(Profile(industry,geo,e,c,priority=priority)) for priority in PRESETS}
        bounded=ix.compare(Profile(industry,geo,e,c,budget=10000))
        assert all(r["capital"]["median"]<=10000 for r in bounded["rows"])
        assert all(r["rank"]==next(q["rank"] for q in baseline["rows"] if q["initiative"]==r["initiative"]) for r in bounded["rows"])
        cases.append({"cohort_companies":baseline["cohort_companies"],"eligible":baseline["eligible_initiatives"],
                      "suppressed":baseline["suppressed"],"within_budget":len(bounded["rows"]),
                      "priority_changes_top":len({r["rows"][0]["initiative"] for r in ranks.values() if r["rows"]})>1,
                      "seconds":round(elapsed,4)})
        o=ix.outcomes.loc[ix.outcomes.industry_name.eq(industry)&ix.outcomes.geography_name.eq(geo)]
        for _,company in pp.sample(n=min(5,len(pp)),random_state=42).iterrows():
            held=company[GROUP]
            result=ix.compare(Profile(industry,geo,float(company.employees),float(company.emissions_t_CO2e)),exclude_company=held)
            actual=o.loc[o[GROUP].eq(held)].dropna(subset=OUTCOMES).set_index("initiative_name")
            for r in result["rows"]:
                if r["initiative"] not in actual.index:continue
                row=actual.loc[r["initiative"]]
                for key,col in zip(errors,OUTCOMES):
                    errors[key]["weighted"].append(abs(float(row[col])-r[key]["median"]))
                    errors[key]["unweighted"].append(abs(float(row[col])-r[key]["unweighted_median"]))
    evaluation={k:{"matched_outcomes":len(v["weighted"]),
                   "weighted_mae":float(np.mean(v["weighted"])) if v["weighted"] else None,
                   "unweighted_mae":float(np.mean(v["unweighted"])) if v["unweighted"] else None}
                for k,v in errors.items()}
    assert cases and all(v["matched_outcomes"]>0 for v in evaluation.values())
    report={"index_build_seconds":round(build,3),"cohort_cases":cases,"held_company_comparison":evaluation,
            "interpretation":"Retrospective diagnostic on up to 40 sampled companies in eight largest eligible cohorts; not an independent prospective validation. Errors are over matched company-initiative outcomes, not equally weighted companies."}
    out=Path("results-validation");out.mkdir(exist_ok=True)
    (out/"decision-audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":run()
