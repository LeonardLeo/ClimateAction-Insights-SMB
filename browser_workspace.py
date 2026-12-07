"""Exercise actual local workspace using a deterministic invented demo.

Screenshots intentionally use fictional records, not restricted company data.
"""
from pathlib import Path
from threading import Thread
from werkzeug.serving import make_server
from playwright.sync_api import sync_playwright
from climate_app import create_app
from climate_validation import GROUP,CARBON,FINANCIAL,CAPEX
import pandas as pd, numpy as np, base64

def demo():
    rng=np.random.default_rng(42)
    scenarios=[("LED lighting retrofit",8,4200,6000),("Heat recovery",21,7800,18000),
        ("Electric fleet transition",35,12000,52000),("Building insulation",17,5300,23000),
        ("Compressed air optimisation",13,6100,9000),("Solar photovoltaic system",29,9900,35000),
        ("Smart energy controls",11,4900,7500),("High-efficiency motors",15,7100,14000),
        ("Process heat electrification",45,3000,73000)]
    rows=[]
    for i in range(42):
        for j,(name,c,f,k) in enumerate(scenarios):
            if (i+j)%7==0:continue
            rows.append({GROUP:i,"industry_name":"Manufacturing (illustrative)","geography_name":"Example region",
                "initiative_name":name,"employees":20+i*3,"emissions_t_CO2e":25+i*4,
                CARBON:float(c*rng.uniform(.5,1.6)),FINANCIAL:float(f*rng.uniform(-.3,1.7)),CAPEX:float(k*rng.uniform(.65,1.35))})
    return pd.DataFrame(rows)

def shot(page,name):
    out=Path("results-validation/workspace");out.mkdir(parents=True,exist_ok=True)
    page.evaluate("window.scrollTo(0,0)")
    data=page.screenshot(path=str(out/(name+".jpg")),type="jpeg",quality=80,full_page=True)
    encoded=base64.b64encode(data).decode()
    for i in range(0,len(encoded),6000):print(f"WORKSPACE_{name}_{i//6000} "+encoded[i:i+6000],flush=True)

def run():
    server=make_server("127.0.0.1",8062,create_app(demo()))
    Thread(target=server.serve_forever,daemon=True).start()
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch(); page=browser.new_page(viewport={"width":1440,"height":1000})
            page.goto("http://127.0.0.1:8062/workspace")
            page.get_by_role("button",name="Find initiatives").click()
            page.get_by_role("heading",name="Ranked initiatives").wait_for()
            assert page.locator("tbody tr").count()==6
            assert "Page 1 of 2" in page.locator(".pagination").inner_text()
            shot(page,"desktop")
            page.get_by_role("link",name="Next").click()
            assert page.locator("tbody tr").count()==3
            page.get_by_role("link",name="Previous").click()
            page.locator("input[name=selected]").nth(0).check();page.locator("input[name=selected]").nth(1).check()
            page.get_by_role("button",name="Compare selected").click()
            page.get_by_role("heading",name="Side-by-side comparison").wait_for()
            assert page.locator(".compare-grid article").count()==2
            assert page.locator(".ranked").count()==0
            shot(page,"comparison")
            page.get_by_role("link",name="Close comparison").click()
            page.locator(".all-compare summary").click()
            options=page.locator("#compare-option-0 option").all_text_contents()
            assert len(options)==10
            page.locator("#compare-option-0").select_option(index=1)
            page.locator("#compare-option-1").select_option(index=9)
            page.get_by_role("button",name="Compare alternatives").click()
            assert page.locator(".compare-grid article").count()==2
            page.get_by_role("link",name="Close comparison").click()
            page.locator("#budget").fill("10000")
            page.get_by_role("button",name="Find initiatives").click()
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
            shot(page,"mobile")
            browser.close()
    finally:server.shutdown()
    print("WORKSPACE_BROWSER_PASS")

if __name__=="__main__":run()
