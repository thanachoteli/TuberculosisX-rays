import re, time, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

BASE = ("https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/"
        "Shenzhen-Hospital-CXR-Set/CXR_png/")
OUT = Path("ChinaSet_AllFiles/CXR_png"); OUT.mkdir(parents=True, exist_ok=True)

html = urllib.request.urlopen(BASE + "index.html").read().decode()
names = sorted(set(re.findall(r"CHNCXR_\d{4}_[01]\.png", html)))
print(len(names), "files found")

def get(name):
    dest = OUT / name
    if dest.exists() and dest.stat().st_size > 0:
        return
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(BASE + name, dest)
            return
        except Exception as e:
            time.sleep(2)
    print("FAILED:", name)

with ThreadPoolExecutor(4) as ex:
    list(ex.map(get, names))
print("done")