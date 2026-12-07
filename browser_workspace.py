"""Exercise actual local workspace using a deterministic invented demo.

Screenshots intentionally use fictional records, not restricted company data.
"""
from pathlib import Path
from threading import Thread
from werkzeug.serving import make_server
from playwright.sync_api import sync_playwright
from climate_app import create_app
from climate_validation import GROUP,CARBON,FINANCIAL,CAPEX
import pandas as pd, numpy as np, base64, os

from demo_data import demo

def audit_accessibility(page,name):
    path=os.environ.get("AXE_JS")
    if not path:return
    page.add_script_tag(path=path)
    result=page.evaluate("""async()=>await axe.run(document,{runOnly:{type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa']}})""")
    violations=[{"id":v["id"],"impact":v["impact"],"targets":[n["target"] for n in v["nodes"]]} for v in result["violations"]]
    print("ACCESSIBILITY",name,violations,flush=True)
    assert not violations,violations

def shot(page,name):
    out=Path("results-validation/workspace");out.mkdir(parents=True,exist_ok=True)
    page.evaluate("window.scrollTo(0,0)")
    data=page.screenshot(path=str(out/(name+".jpg")),type="jpeg",quality=80,full_page=True)
    encoded=base64.b64encode(data).decode()
    for i in range(0,len(encoded),6000):print(f"WORKSPACE_{name}_{i//6000} "+encoded[i:i+6000],flush=True)

def run():
    server=make_server("127.0.0.1",8062,create_app(demo(),demo_mode=True))
    Thread(target=server.serve_forever,daemon=True).start()
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch(); page=browser.new_page(viewport={"width":1440,"height":1000})
            page.goto("http://127.0.0.1:8062/workspace")
            assert page.get_by_text("Illustrative demo data",exact=False).is_visible()
            page.get_by_role("button",name="Find initiatives").click()
            page.get_by_role("heading",name="Where is the opportunity?").wait_for()
            assert page.locator("tbody tr").count()==6
            assert "Page 1 of 2" in page.locator(".pagination").inner_text()
            assert page.locator(".opportunity-svg .point").count()==9
            assert page.locator(".opportunity").is_visible()
            audit_accessibility(page,"desktop-results")
            page.keyboard.press("Tab")
            assert page.evaluate("document.activeElement !== document.body")
            page.evaluate("document.activeElement.blur()")
            shot(page,"desktop")
            page.locator("#inspect-choice").select_option(index=2)
            assert page.locator("#inspect-name").inner_text() in page.locator("#inspect-choice option").nth(2).inner_text()
            page.locator("#shortlist-add").click()
            page.locator(".point").nth(0).focus();page.keyboard.press("Enter")
            assert page.locator(".point").nth(0).get_attribute("aria-pressed")=="true"
            page.locator("#shortlist-add").click()
            assert page.locator("#map-compare-button").is_enabled()
            page.locator("#map-compare-button").click()
            assert page.locator(".compare-grid article").count()==2
            page.get_by_role("link",name="Close comparison").click()
            page.get_by_role("link",name="Opportunity map").click()
            page.get_by_role("link",name="Initiative directory").click()
            assert page.locator(".ranked").is_visible()
            shot(page,"directory")
            page.screenshot(path="results-validation/workspace/desktop-viewport.png",full_page=False)
            page.get_by_role("link",name="Next").click()
            assert page.locator("tbody tr").count()==3
            page.get_by_role("link",name="Previous").click()
            page.locator("input[name=selected]").nth(0).check();page.locator("input[name=selected]").nth(1).check()
            page.get_by_role("button",name="Compare selected").click()
            page.get_by_role("heading",name="Side-by-side comparison").wait_for()
            assert page.locator(".compare-grid article").count()==2
            assert page.locator(".ranked").count()==0
            audit_accessibility(page,"desktop-comparison")
            shot(page,"comparison")
            page.set_viewport_size({"width":390,"height":844})
            assert page.locator("#mobile-metric").is_visible()
            assert page.locator(".compare-grid [data-metric=carbon]:visible").count()==2
            assert page.locator(".compare-grid [data-metric=capital]:visible").count()==0
            page.locator("#mobile-metric").select_option("capital")
            assert page.locator(".compare-grid [data-metric=capital]:visible").count()==2
            assert page.locator(".compare-grid [data-metric=carbon]:visible").count()==0
            assert page.evaluate("document.documentElement.scrollWidth<=document.documentElement.clientWidth+2")
            audit_accessibility(page,"mobile-comparison")
            shot(page,"mobile_comparison")
            page.locator("#mobile-metric").select_option("all")
            assert page.locator(".compare-grid [data-metric=carbon]:visible").count()==2
            page.set_viewport_size({"width":1440,"height":1000})
            assert not page.locator("#mobile-metric").is_visible()
            page.get_by_role("link",name="Close comparison").click()
            page.locator(".all-compare summary").click()
            options=page.locator("#compare-option-0 option").all_text_contents()
            assert len(options)==10
            page.locator("#compare-option-0").select_option(index=1)
            page.locator("#compare-option-1").select_option(index=9)
            page.locator("#compare-option-2").select_option(index=5)
            page.get_by_role("button",name="Compare alternatives").click()
            assert page.locator(".compare-grid article").count()==3
            page.get_by_role("link",name="Close comparison").click()
            page.locator("#budget").fill("10000")
            page.get_by_role("button",name="Find initiatives").click()
            page.get_by_role("link",name="Initiative directory").click()
            assert 0<page.locator("tbody tr").count()<6
            page.locator("#q").fill("not-a-real-initiative")
            page.get_by_role("button",name="Apply",exact=True).click()
            page.get_by_role("heading",name="No matching initiatives").wait_for()
            page.locator("#q").fill("")
            page.get_by_role("button",name="Apply",exact=True).click()
            page.set_viewport_size({"width":390,"height":844})
            assert page.evaluate("document.documentElement.scrollWidth<=document.documentElement.clientWidth+2")
            assert not page.locator("#profile-form").is_visible()
            page.get_by_role("button",name="Edit profile & preferences").click()
            assert page.locator("#profile-form").is_visible()
            page.get_by_role("button",name="Edit profile & preferences").click()
            page.get_by_role("link",name="Opportunity map").click()
            audit_accessibility(page,"mobile-results")
            assert page.locator(".opportunity-svg .point").count()==3
            shot(page,"mobile")
            page.set_viewport_size({"width":320,"height":720})
            assert page.evaluate("document.documentElement.scrollWidth<=document.documentElement.clientWidth+2")
            assert page.locator(".opportunity").is_visible()
            page.get_by_role("link",name="Initiative directory").click()
            assert page.locator("tbody tr").count()==3
            browser.close()
    finally:server.shutdown()
    print("WORKSPACE_BROWSER_PASS")

if __name__=="__main__":run()
