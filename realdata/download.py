"""
download.py - fetch the three public datasets into data/raw/.

    python3 download.py            # all three
    python3 download.py scania     # just one (scania | metropt3 | phm2010)

Raw files are large (PHM 2010 is ~2.4 GB zipped) and are not stored in git.
Only cleaned feature tables (data/clean/) and results are committed.

Sources
  Scania APS   UCI #421  https://archive.ics.uci.edu/dataset/421
  MetroPT-3    UCI #791  https://archive.ics.uci.edu/dataset/791
  PHM 2010     PHM Society data challenge https://phmsociety.org/?p=4694
               (training cutters c1, c4, c6 - the only ones with wear labels)
"""
import sys
import shutil
import zipfile
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent / "data" / "raw"

SOURCES = {
    "scania": [("https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip",
                "scania/aps.zip")],
    "metropt3": [("https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip",
                  "metropt3/metropt3.zip")],
    "phm2010": [(f"http://cdn.teamholistic.net/phmconference.org/{c}.zip", f"phm2010/{c}.zip")
                for c in ("c1", "c4", "c6")],
}


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  have  {dest.relative_to(RAW)} ({dest.stat().st_size/1e6:,.0f} MB)")
        return
    print(f"  get   {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0)); done = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b); done += len(b)
            if total:
                print(f"\r        {done/1e6:,.0f} / {total/1e6:,.0f} MB", end="", flush=True)
    print()
    tmp.rename(dest)


def unzip_small(zpath):
    """Unzip the UCI archives (PHM zips are read in place, file by file)."""
    with zipfile.ZipFile(zpath) as z:
        z.extractall(zpath.parent)
    for inner in list(zpath.parent.glob("*.zip")):   # UCI zips can nest
        if inner != zpath:
            with zipfile.ZipFile(inner) as z:
                z.extractall(zpath.parent)


if __name__ == "__main__":
    want = sys.argv[1:] or list(SOURCES)
    for name in want:
        print(f"[{name}]")
        for url, rel in SOURCES[name]:
            fetch(url, RAW / rel)
        if name != "phm2010":
            unzip_small(RAW / SOURCES[name][0][1])
    print("done")
