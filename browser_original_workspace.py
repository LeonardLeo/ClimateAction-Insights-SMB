"""End-to-end original-source check; no raw-record screenshots."""
from threading import Thread
from werkzeug.serving import make_server
from playwright.sync_api import sync_playwright
from climate_app import create_app
from climate_validation import load_frame,SOURCE

def run():
    server=make_server("127.0.0.1",8063,create_app(load_frame(SOURCE)))
    Thread(target=server.serve_forever,daemon=True).start()
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch()
            page=browser.new_page(viewport={"width":1440,"height":900})
            page.goto("http://127.0.0.1:8063/workspace")
            assert page.get_by_text("Illustrative demo data",exact=False).count()==0
            page.locator("#industry").select_option("J: INFORMATION AND COMMUNICATION")
            page.locator("#geography").select_option("City of London")
            page.locator("#employees").fill("50")
            page.locator("#emissions").fill("100")
            page.get_by_role("button",name="Find initiatives").click()
            page.get_by_role("link",name="Initiative directory").click()
            page.get_by_role("heading",name="Ranked initiatives").wait_for()
            assert page.locator("tbody tr").count()==6
            assert "Page 1 of" in page.locator(".pagination").inner_text()
            page.locator("input[name=selected]").nth(0).check()
            page.locator("input[name=selected]").nth(1).check()
            page.get_by_role("button",name="Compare selected").click()
            assert page.locator(".compare-grid article").count()==2
            page.get_by_role("link",name="Close comparison").click()
            page.locator("#budget").fill("10000")
            page.get_by_role("button",name="Find initiatives").click()
            assert page.locator("tbody tr").count()>0
            page.set_viewport_size({"width":390,"height":844})
            assert page.evaluate("document.documentElement.scrollWidth<=document.documentElement.clientWidth+2")
            assert not page.locator("#profile-form").is_visible()
            browser.close()
    finally:
        server.shutdown()
    print("ORIGINAL_DATA_WORKSPACE_PASS")

if __name__=="__main__":run()
