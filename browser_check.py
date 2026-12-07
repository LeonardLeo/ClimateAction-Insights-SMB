"""Test the local app with the original Parquet and verify the compatibility endpoint."""
from pathlib import Path
import subprocess,sys,time,urllib.request,json,base64
from playwright.sync_api import sync_playwright

OUT=Path("results-validation/browser");OUT.mkdir(parents=True,exist_ok=True)
URL="http://127.0.0.1:8060/classic"
process=subprocess.Popen([sys.executable,"climate_app.py"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
    for _ in range(100):
        try:
            with urllib.request.urlopen(URL,timeout=2) as r:
                if r.status==200:break
        except OSError:time.sleep(.5)
    else:raise RuntimeError("App unavailable")
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True)
        page=browser.new_page(viewport={"width":1440,"height":1000})
        page.goto(URL)
        page.locator("#industry").select_option("J: INFORMATION AND COMMUNICATION")
        page.locator("#geography").select_option("City of London")
        page.locator("#employees").fill("50");page.locator("#emissions").fill("100")
        page.get_by_role("button",name="Compare initiatives").click()
        page.get_by_role("heading",name="Prioritised initiatives").wait_for()
        assert page.locator(".initiative").count()>0
        for name,width,height in [("desktop",1440,1000),("mobile",390,844)]:
            page.set_viewport_size({"width":width,"height":height})
            assert page.evaluate("document.documentElement.scrollWidth<=document.documentElement.clientWidth+2")
            assert page.get_by_role("heading",name="Prioritised initiatives").is_visible()
        print("CLIMATE_BROWSER_PASS",page.locator(".initiative").count())
        browser.close()
finally:
    process.terminate();process.wait(timeout=10)
