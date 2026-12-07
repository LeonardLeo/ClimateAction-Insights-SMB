"""Company-balanced historical evidence for initiative screening.

The intervals are descriptive weighted quartiles, not predictive confidence
intervals. Ranking is relative to a fixed eligible cohort and never represents
the probability of a successful intervention.
"""
from dataclasses import dataclass
import math
import numpy as np
import pandas as pd
from climate_validation import GROUP, COHORT, CARBON, FINANCIAL, CAPEX

PROFILE = ["employees", "emissions_t_CO2e"]
OUTCOMES = [CARBON, FINANCIAL, CAPEX]
PRESETS = {"balanced": (.4,.4,.2), "carbon": (.7,.2,.1),
           "financial": (.2,.7,.1), "capital": (.2,.2,.6)}
MIN_COMPANIES = 5
MIN_EFFECTIVE = 3.0

@dataclass(frozen=True)
class Profile:
    industry: str
    geography: str
    employees: float
    emissions: float
    priority: str = "balanced"
    budget: float | None = None
    min_companies: int = MIN_COMPANIES

    def __post_init__(self):
        if not self.industry.strip() or not self.geography.strip():
            raise ValueError("Select an industry and geography.")
        if not math.isfinite(self.employees) or not 1 <= self.employees <= 1e7:
            raise ValueError("Employees must be between 1 and 10,000,000.")
        if not math.isfinite(self.emissions) or not 0 <= self.emissions <= 1e12:
            raise ValueError("Emissions must be finite and nonnegative (maximum 1 trillion).")
        if self.priority not in PRESETS:
            raise ValueError("Unknown ranking priority.")
        if self.budget is not None and (not math.isfinite(self.budget) or self.budget < 0):
            raise ValueError("Budget must be finite and nonnegative.")
        if not isinstance(self.min_companies,int) or not MIN_COMPANIES <= self.min_companies <= 100:
            raise ValueError("Minimum support must be 5–100 companies.")

def weighted_quantiles(values, weights, probs=(.25,.5,.75)):
    """Inverse weighted empirical CDF, with explicit validation."""
    v,w=np.asarray(values,dtype=float),np.asarray(weights,dtype=float)
    if v.ndim!=1 or v.shape!=w.shape or not len(v):
        raise ValueError("Expected equal nonempty vectors.")
    if not np.isfinite(v).all() or not np.isfinite(w).all() or (w<=0).any():
        raise ValueError("Expected finite outcomes and positive weights.")
    p=np.asarray(probs,dtype=float)
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise ValueError("Quantile probabilities must be between zero and one.")
    order=np.argsort(v,kind="stable");v=v[order];w=w[order]/w.max()
    cum=np.cumsum(w); ix=np.minimum(np.searchsorted(cum,p*cum[-1],side="left"),len(v)-1)
    return [float(x) for x in v[ix]]

def effective_size(weights):
    w=np.asarray(weights,dtype=float)
    if w.ndim!=1 or not len(w) or not np.isfinite(w).all() or (w<=0).any():
        raise ValueError("Expected positive finite weights.")
    w=w/w.max()
    return float(w.sum()**2/(w@w))

def pareto_flags(rows):
    """Maximise carbon and financial medians; minimise capital median."""
    a=np.array([[r["carbon"]["median"],r["financial"]["median"],-r["capital"]["median"]] for r in rows])
    return [not bool(np.any(np.all(a>=x,axis=1)&np.any(a>x,axis=1))) for x in a]

class EvidenceIndex:
    """Preaggregate one company profile and one outcome row per initiative.

    Company profiles are measured across the selected industry/geography
    cohort, not separately for each initiative. This keeps a company's
    similarity weight consistent wherever it contributes.
    """
    def __init__(self, frame):
        cols=[GROUP,*COHORT,"initiative_name",*PROFILE,*OUTCOMES]
        f=frame[cols].copy()
        for c in PROFILE+OUTCOMES:
            f[c]=pd.to_numeric(f[c],errors="coerce").replace([np.inf,-np.inf],np.nan)
        for c in PROFILE+[CAPEX]:
            f.loc[f[c]<0,c]=np.nan
        f=f.dropna(subset=[GROUP,*COHORT,"initiative_name"])
        keys=[*COHORT,GROUP]
        self.profiles=f.groupby(keys,observed=True)[PROFILE].median().reset_index()
        self.outcomes=f.groupby([*keys,"initiative_name"],observed=True)[OUTCOMES].median().reset_index()
        self.cohorts={}
        for (industry,geo),g in self.profiles.groupby(COHORT,observed=True):
            n=len(g)
            if n>=MIN_COMPANIES:
                self.cohorts[(str(industry),str(geo))]=n

    def compare(self, profile, *, exclude_company=None):
        key=(profile.industry,profile.geography)
        if key not in self.cohorts:
            raise ValueError("The selected industry/geography cohort is unavailable.")
        p=self.profiles
        p=p.loc[p.industry_name.eq(key[0])&p.geography_name.eq(key[1])].copy()
        if exclude_company is not None:p=p.loc[p[GROUP].ne(exclude_company)]
        total=len(p)
        p=p.dropna(subset=PROFILE)
        distance=np.abs(np.log1p(p.employees)-np.log1p(profile.employees))+np.abs(np.log1p(p.emissions_t_CO2e)-np.log1p(profile.emissions))
        p["weight"]=1/(1+distance)
        o=self.outcomes
        o=o.loc[o.industry_name.eq(key[0])&o.geography_name.eq(key[1])]
        merged=o.merge(p[[GROUP,"weight"]],on=GROUP,how="inner",validate="many_to_one")
        rows=[]; suppressed={"insufficient_joint_support":0,"low_effective_support":0}
        for name,g in merged.groupby("initiative_name",observed=True):
            # Same contributors for all three dimensions, so the trade-off is comparable.
            complete=g.dropna(subset=OUTCOMES)
            if len(complete)<profile.min_companies:
                suppressed["insufficient_joint_support"]+=1;continue
            w=complete.weight.to_numpy()
            ess=effective_size(w)
            if ess+1e-10<MIN_EFFECTIVE:
                suppressed["low_effective_support"]+=1;continue
            row={"initiative":str(name),"support_companies":len(complete),
                 "effective_companies":ess,"available_companies":len(g)}
            for col,label in zip(OUTCOMES,["carbon","financial","capital"]):
                q1,med,q3=weighted_quantiles(complete[col],w)
                row[label]={"q1":q1,"median":med,"q3":q3,
                            "unweighted_median":weighted_quantiles(complete[col],np.ones(len(complete)),(.5,))[0]}
            row["negative_financial_share"]=float(w[complete[FINANCIAL].to_numpy()<0].sum()/w.sum())
            row["within_budget_share"]=None if profile.budget is None else float(w[complete[CAPEX].to_numpy()<=profile.budget].sum()/w.sum())
            rows.append(row)
        if rows:
            measures=pd.DataFrame([{"carbon":r["carbon"]["median"],"financial":r["financial"]["median"],"capital":-r["capital"]["median"]} for r in rows])
            ranks=measures.rank(pct=True,method="average").to_numpy()
            scores=ranks@np.asarray(PRESETS[profile.priority])
            for r,score,front,rank_values in zip(rows,scores,pareto_flags(rows),ranks):
                r["score"]=float(score);r["pareto"]=front
                r["rank_components"]=dict(zip(["carbon","financial","capital"],map(float,rank_values)))
                r["median_within_budget"]=profile.budget is None or r["capital"]["median"]<=profile.budget
            rows.sort(key=lambda r:(-r["score"],-r["support_companies"],r["initiative"]))
            for i,r in enumerate(rows,1):r["rank"]=i
        return {"cohort_companies":total,"matched_companies":len(p),
                "eligible_initiatives":len(rows),"suppressed":suppressed,
                "budget_excluded":sum(not r["median_within_budget"] for r in rows),
                "rows":[r for r in rows if r["median_within_budget"]],
                "weights":dict(zip(["carbon","financial","capital"],PRESETS[profile.priority]))}
