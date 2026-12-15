
import argparse, re, time, urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/"
SETS = {
    "montgomery": dict(
        base=ROOT + "Montgomery-County-CXR-Set/MontgomerySet/CXR_png/",
        out="data/MontgomerySet/CXR_png", pattern=r"MCUCXR_\d{4}_[01]\.png", expected=138),
    "shenzhen": dict(
        base=ROOT + "Shenzhen-Hospital-CXR-Set/CXR_png/",
        out="data/ChinaSet_AllFiles/CXR_png", pattern=r"CHNCXR_\d{4}_[01]\.png", expected=662),
}


def fetch(url, dest, tries=4):
    tmp = dest.with_suffix(".part")
    for i in range(tries):
        try:
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dest)       
            return True
        except Exception:
            time.sleep(2 * (i + 1))
    return False


def download(name, cfg, workers=4):
    out = Path(cfg["out"]); out.mkdir(parents=True, exist_ok=True)
    html = urllib.request.urlopen(cfg["base"] + "index.html", timeout=60).read().decode("utf-8", "ignore")
    # File numbers are NOT contiguous (e.g. MCUCXR_0007 is absent), so read names from the index.
    files = sorted(set(re.findall(cfg["pattern"], html)))
    print(f"[{name}] {len(files)} files listed (expected {cfg['expected']})")
    todo = [f for f in files if not (out / f).exists()]
    print(f"[{name}] downloading {len(todo)} files, {len(files) - len(todo)} already present")
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(lambda f: (f, fetch(cfg["base"] + f, out / f)), todo))
    failed = [f for f, ok in results if not ok]
    have = len(list(out.glob("*.png")))
    print(f"[{name}] done: {have}/{cfg['expected']} files in {out}" + (f" | FAILED: {failed}" if failed else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(SETS))
    a = ap.parse_args()
    for n, cfg in SETS.items():
        if a.only in (None, n):
            download(n, cfg)
