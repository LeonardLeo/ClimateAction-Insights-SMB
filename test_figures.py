import json,unittest
from pathlib import Path
from xml.etree import ElementTree as ET
from render_decision_report import render
from render_regression_report import render as regression
class FigureTests(unittest.TestCase):
    def test_peer_figure(self):
        p=Path("docs/evaluation/decision-audit.json")
        svg=render(json.loads(p.read_text()))
        self.assertEqual(svg,Path("docs/evaluation/similarity-weighting.svg").read_text())
        ET.fromstring(svg)
    def test_regression_figure(self):
        svg=regression(json.loads(Path("docs/evaluation/regression-summary.json").read_text()))
        self.assertEqual(svg,Path("docs/model-comparison.svg").read_text())
        ET.fromstring(svg)
if __name__=="__main__":unittest.main()
