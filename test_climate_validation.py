import unittest
import numpy as np
import pandas as pd
from climate_validation import weighted_median,peer_evidence,grouped_indices,NUMERIC,CATEGORY,TARGETS,CAPEX

class ValidationTests(unittest.TestCase):
    def test_weighted_median(self):
        self.assertEqual(weighted_median([1,10,20],[1,5,1]),10)
        self.assertEqual(weighted_median([1,float("nan"),20],[1,100,1]),1)
    def test_group_split(self):
        groups=pd.Series(["A","A","B","B","C","D","E","F","G","H"])
        tr,te=grouped_indices(groups)
        self.assertFalse(set(groups.iloc[tr])&set(groups.iloc[te]))
    def test_suppression_and_company_balancing(self):
        rows=[]
        for i in range(5):
            row={"company_id":i,"industry_name":"Industry","geography_name":"Region","initiative_name":"LED",
                 "employees":10,"emissions_t_CO2e":2,TARGETS[0]:2,TARGETS[1]:10,CAPEX:5}
            rows.append(row)
        frame=pd.DataFrame(rows+[rows[0]]*20)
        result=peer_evidence(frame,"Industry","Region",10,2)
        self.assertEqual(result[0]["support_companies"],5)
        self.assertEqual(result[0]["peer_financial_median"],10)
        self.assertEqual(peer_evidence(frame.loc[frame.company_id<4],"Industry","Region",10,2),[])
    def test_no_target_features(self):
        self.assertFalse(set(TARGETS)&set(NUMERIC+CATEGORY))

if __name__=="__main__":unittest.main()
