"""Verify the delivered ZIP can run without any original company records."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,sys,time,urllib.request,zipfile

def run():
    archive=Path("results-validation/ClimateAction-Insights-Local-Explorer.zip")
    with TemporaryDirectory() as tmp,zipfile.ZipFile(archive) as z:
        assert not any(n.endswith((".parquet",".csv",".pkl")) for n in z.namelist())
        z.extractall(tmp)
        subprocess.run([sys.executable,"-m","unittest","-v","test_climate_validation","test_climate_app","test_decision_engine","test_workspace"],cwd=tmp,check=True)
        proc=subprocess.Popen([sys.executable,"climate_app.py","--demo","--port","8064"],cwd=tmp,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8064/workspace",timeout=1) as response:
                        assert b"Illustrative demo data" in response.read()
                    break
                except OSError:
                    if proc.poll() is not None:raise RuntimeError("Packaged server exited")
                    time.sleep(.1)
            else:raise RuntimeError("Packaged server unavailable")
        finally:
            proc.terminate();proc.wait(timeout=10)
    print("PACKAGED_DEMO_PASS")

if __name__=="__main__":run()
