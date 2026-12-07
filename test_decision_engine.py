import unittest
import numpy as np
import pandas as pd
from decision_engine import EvidenceIndex, Profile, weighted_quantiles, effective_size, pareto_flags
from climate_validation import GROUP,CARBON,FINANCIAL,CAPEX

def fixture():
    rows=[]
    for i in range(8):
        for name,c,f,k in [("Lighting",10,100,100),("Heat pump",30,50,300),("Dominated",5,-10,500)]:
            rows.append({GROUP:i,"industry_name":"Manufacturing","geography_name":"North",
                "initiative_name":name,"employees":10+i*10,"emissions_t_CO2e":10+i*5,
                CARBON:c+i,FINANCIAL:f-i*20,CAPEX:k+i*10})
    return pd.DataFrame(rows)

def profile(**kw):
    return Profile(**({"industry":"Manufacturing","geography":"North","employees":50,"emissions":30}|kw))

class DecisionTests(unittest.TestCase):
    def test_weighted_quantile_and_effective_support(self):
        self.assertEqual(weighted_quantiles([1,2,3,4],[1]*4),[1,2,3])
        self.assertEqual(weighted_quantiles([1,9],[1,10]),[9,9,9])
        self.assertAlmostEqual(effective_size([1]*8),8)
        self.assertEqual(weighted_quantiles([1,2,3,4],[1]*4,(.5,))[0],2)
        self.assertLess(effective_size([1,.001,.001,.001,.001]),3)
        for w in ([0,1],[float("nan"),1],[-1,1]):
            with self.assertRaises(ValueError):weighted_quantiles([1,2],w)
    def test_all_results_and_pareto(self):
        result=EvidenceIndex(fixture()).compare(profile())
        self.assertEqual(result["eligible_initiatives"],3)
        by={r["initiative"]:r for r in result["rows"]}
        self.assertFalse(by["Dominated"]["pareto"])
        self.assertTrue(by["Lighting"]["pareto"])
        self.assertTrue(by["Heat pump"]["pareto"])
        self.assertGreater(by["Lighting"]["negative_financial_share"],0)
        for r in result["rows"]:
            self.assertEqual(r["support_companies"],8)
            for c in ["carbon","financial","capital"]:
                self.assertLessEqual(r[c]["q1"],r[c]["median"])
                self.assertLessEqual(r[c]["median"],r[c]["q3"])
    def test_budget_does_not_rerank(self):
        ix=EvidenceIndex(fixture())
        all_rows=ix.compare(profile())["rows"]
        filtered=ix.compare(profile(budget=200))
        self.assertEqual(filtered["budget_excluded"],2)
        self.assertEqual(len(filtered["rows"]),1)
        r=filtered["rows"][0]
        self.assertEqual(r["rank"],next(x["rank"] for x in all_rows if x["initiative"]==r["initiative"]))
        self.assertEqual(r["within_budget_share"],1)
    def test_priorities_change_rank(self):
        ix=EvidenceIndex(fixture())
        self.assertEqual(ix.compare(profile(priority="carbon"))["rows"][0]["initiative"],"Heat pump")
        self.assertEqual(ix.compare(profile(priority="capital"))["rows"][0]["initiative"],"Lighting")
    def test_joint_support_not_separate_counts(self):
        f=fixture()
        # Eight contributors, six per outcome, but only four jointly complete.
        f.loc[(f.initiative_name=="Lighting")&f[GROUP].isin([0,1]),CARBON]=np.nan
        f.loc[(f.initiative_name=="Lighting")&f[GROUP].isin([2,3]),FINANCIAL]=np.nan
        result=EvidenceIndex(f).compare(profile())
        self.assertEqual(result["suppressed"]["insufficient_joint_support"],1)
        self.assertNotIn("Lighting",[r["initiative"] for r in result["rows"]])
    def test_company_repeat_and_exclusion(self):
        f=fixture();extra=pd.concat([f.iloc[[0]]]*25,ignore_index=True)
        a=EvidenceIndex(f).compare(profile())
        b=EvidenceIndex(pd.concat([f,extra],ignore_index=True)).compare(profile())
        self.assertEqual(a,b)
        c=EvidenceIndex(f).compare(profile(),exclude_company=0)
        self.assertEqual(c["cohort_companies"],7)
        self.assertEqual(c["rows"][0]["support_companies"],7)
    def test_missing_profile_and_invalid_capital(self):
        f=fixture();f.loc[f[GROUP]==0,"employees"]=np.nan
        f.loc[(f[GROUP]==1)&(f.initiative_name=="Lighting"),CAPEX]=-1
        r=EvidenceIndex(f).compare(profile())
        self.assertEqual(r["matched_companies"],7)
        self.assertEqual(next(x for x in r["rows"] if x["initiative"]=="Lighting")["support_companies"],6)
    def test_invalid_requests_fail_closed(self):
        for kw in ({"employees":0},{"emissions":float("nan")},{"priority":"unknown"},{"budget":-1},{"min_companies":4}):
            with self.assertRaises(ValueError):profile(**kw)
        with self.assertRaises(ValueError):EvidenceIndex(fixture()).compare(profile(geography="Unknown"))
    def test_effective_support_suppression(self):
        f=fixture().astype({"employees":float,"emissions_t_CO2e":float})
        f.loc[f[GROUP]!=0,"employees"]=1e30
        f.loc[f[GROUP]!=0,"emissions_t_CO2e"]=1e30
        f.loc[f[GROUP]==0,"employees"]=50
        f.loc[f[GROUP]==0,"emissions_t_CO2e"]=30
        r=EvidenceIndex(f).compare(profile())
        self.assertEqual(r["eligible_initiatives"],0)
        self.assertEqual(r["suppressed"]["low_effective_support"],3)

if __name__=="__main__":unittest.main()
