import unittest
import pandas as pd
from climate_app import create_app
from climate_validation import CARBON,FINANCIAL,CAPEX

class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame=pd.DataFrame([{"company_id":i,"industry_name":"Manufacturing","geography_name":"Region A","initiative_name":"LED lighting","employees":20+i,"emissions_t_CO2e":10+i,CARBON:5+i,FINANCIAL:-100+i*10,CAPEX:1000} for i in range(6)])
    def test_profile_and_results(self):
        c=create_app(self.frame).test_client()
        self.assertEqual(c.get("/classic").status_code,200)
        r=c.get("/classic?industry=Manufacturing&geography=Region+A&employees=25&emissions=15")
        self.assertEqual(r.status_code,200)
        self.assertIn(b"LED lighting",r.data)
        self.assertIn(b"6 contributing companies",r.data)
        self.assertIn(b"Historical evidence",r.data)
    def test_home_opens_current_workspace(self):
        c=create_app(self.frame).test_client()
        r=c.get("/")
        self.assertEqual(r.status_code,302)
        self.assertEqual(r.headers["Location"],"/workspace")
        self.assertIn(b"Initiative explorer",c.get("/",follow_redirects=True).data)
    def test_invalid_input(self):
        r=create_app(self.frame).test_client().get("/classic?employees=nan&emissions=5")
        self.assertIn(b'role="alert"',r.data)
        self.assertNotIn(b"LED lighting",r.data)

if __name__=="__main__":unittest.main()
