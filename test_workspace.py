import unittest
from climate_app import create_app
from workspace import shared_ranges
from test_decision_engine import fixture

class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.client=create_app(fixture()).test_client()
        self.query={"industry":"Manufacturing","geography":"North","employees":"50","emissions":"30"}
    def test_initial_and_budget(self):
        self.assertIn(b"Start with a company profile",self.client.get("/workspace").data)
        r=self.client.get("/workspace",query_string=self.query|{"budget":"200"})
        self.assertIn(b"Lighting",r.data);self.assertNotIn(b"Heat pump",r.data)
    def test_search_sort(self):
        r=self.client.get("/workspace",query_string=self.query|{"q":"heat","sort":"carbon"})
        table=r.data.split(b"<tbody>",1)[1].split(b"</tbody>",1)[0]
        self.assertIn(b"Heat pump",table);self.assertNotIn(b"Lighting",table)
        self.assertIn(b'<option value="Lighting">',r.data)
    def test_compare(self):
        r=self.client.get("/workspace",query_string=self.query|{"selected":["Lighting","Heat pump"]})
        self.assertIn(b"Side-by-side comparison",r.data)
        self.assertIn(b"Middle 50%",r.data)
        self.assertIn(b"range-track",r.data)
        self.assertIn(b"Relative priority score",r.data)
    def test_unavailable_cohort(self):
        r=self.client.get("/workspace",query_string=self.query|{"geography":"Other"})
        self.assertIn(b'The selected industry/geography cohort is unavailable',r.data)
        self.assertNotIn(b"Lighting",r.data)
    def test_invalid_comparison(self):
        r=self.client.get("/workspace",query_string=self.query|{"selected":["Lighting"]})
        self.assertIn(b"Choose two or three",r.data)
    def test_no_results_after_search(self):
        r=self.client.get("/workspace",query_string=self.query|{"q":"doesnotexist"})
        self.assertIn(b"No matching initiatives",r.data)
    def test_equal_ranges_and_shared_scale(self):
        a=[{k:{"q1":2,"median":2,"q3":2} for k in ("carbon","financial","capital")} for _ in range(2)]
        self.assertEqual(shared_ranges(a)[0]["carbon"]["range_plot"]["mid"],50)
        a[1]["carbon"]={"q1":4,"median":5,"q3":6}
        r=shared_ranges(a)
        self.assertEqual(r[0]["carbon"]["range_plot"]["left"],0)
        self.assertEqual(r[1]["carbon"]["range_plot"]["mid"],75)
if __name__=="__main__":unittest.main()
