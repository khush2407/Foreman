"""
03a_phm2010_features.py - turn the raw PHM 2010 cut files into one feature table.

Input : data/raw/phm2010/  (the Kaggle zip, or the original c1/c4/c6 zips,
        or already-extracted folders - all three layouts work)
Output: data/clean/phm2010_features.csv.gz  (one row per cut, ~945 rows)

Each cut file has 7 channels sampled at 50 kHz (about 200k rows):
  Fx, Fy, Fz (force, N) | Vx, Vy, Vz (vibration, g) | AE_RMS (V)
Per channel we keep time-domain statistics and the share of energy in five
frequency bands. Only numpy + pandas are needed, so it runs anywhere.
"""
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "phm2010"

CH = ["Fx", "Fy", "Fz", "Vx", "Vy", "Vz", "AE"]
FS = 50_000
BANDS = [(0, 500), (500, 2000), (2000, 5000), (5000, 10000), (10000, 25000)]
CUTTERS = {1, 4, 6}                      # the three cutters with wear labels
CUT_RE = re.compile(r"c_?(\d)_(\d{3})\.csv$")
WEAR_RE = re.compile(r"c(\d)_wear\.csv$")


def feats(x):
    out = {}
    n = len(x)
    freqs = np.fft.rfftfreq(n, 1 / FS)
    for j, c in enumerate(CH):
        s = x[:, j].astype(np.float64)
        mu, sd = s.mean(), s.std()
        z = (s - mu) / (sd + 1e-12)
        rms = np.sqrt(np.mean(s ** 2)); pk = np.max(np.abs(s))
        out.update({f"{c}_mean": mu, f"{c}_std": sd, f"{c}_rms": rms, f"{c}_peak": pk,
                    f"{c}_p2p": s.max() - s.min(), f"{c}_skew": np.mean(z ** 3),
                    f"{c}_kurt": np.mean(z ** 4), f"{c}_crest": pk / (rms + 1e-12)})
        if c != "AE":                      # AE is already an RMS envelope
            P = np.abs(np.fft.rfft(s - mu)) ** 2
            tot = P.sum() + 1e-12
            for lo, hi in BANDS:
                out[f"{c}_band_{lo//1000}_{hi//1000}k"] = P[(freqs >= lo) & (freqs < hi)].sum() / tot
            out[f"{c}_centroid_hz"] = (freqs * P).sum() / tot
    f = x[:, :3].astype(np.float64)
    res = np.sqrt((f ** 2).sum(1))
    out["F_res_mean"], out["F_res_rms"] = res.mean(), np.sqrt(np.mean(res ** 2))
    v = x[:, 3:6].astype(np.float64)
    out["V_res_rms"] = np.sqrt(np.mean((v ** 2).sum(1)))
    out["n_samples"] = n
    return out


def members():
    """Yield (name, bytes-reader) for every csv we need, whatever the layout."""
    for p in sorted(RAW.rglob("*")):
        if p.suffix == ".csv":
            yield p.name, (lambda p=p: open(p, "rb"))
        elif p.suffix == ".zip" and p.stat().st_size > 1000:
            yield from from_zip(zipfile.ZipFile(p))


def from_zip(z):
    for n in z.namelist():
        if n.endswith(".zip"):
            yield from from_zip(zipfile.ZipFile(io.BytesIO(z.read(n))))
        elif n.endswith(".csv"):
            yield Path(n).name, (lambda n=n, z=z: z.open(n))


def extract(cutters):
    rows, wear, done = [], [], set()
    for name, opener in members():
        m, w = CUT_RE.search(name), WEAR_RE.search(name)
        if w and int(w.group(1)) in cutters:
            d = pd.read_csv(opener())
            d.columns = ["cut", "flute_1", "flute_2", "flute_3"]
            d["cutter"] = int(w.group(1)); wear.append(d)
        elif m and int(m.group(1)) in cutters:
            key = (int(m.group(1)), int(m.group(2)))
            if key in done:
                continue
            x = pd.read_csv(opener(), header=None).to_numpy(np.float32)
            r = feats(x); r["cutter"], r["cut"] = key; rows.append(r); done.add(key)
            if len(rows) % 50 == 0:
                print(f"  c{key[0]}: {len(rows)} cuts", flush=True)
    return pd.DataFrame(rows).merge(pd.concat(wear), on=["cutter", "cut"], how="left")


if __name__ == "__main__":
    # one cutter per call keeps each run short; finished cutters are skipped
    clean = ROOT / "data" / "clean"; clean.mkdir(parents=True, exist_ok=True)
    todo = [int(a) for a in sys.argv[1:]] or sorted(CUTTERS)
    for c in todo:
        part = clean / f"phm2010_c{c}.csv.gz"
        if not part.exists():
            extract({c}).sort_values("cut").to_csv(part, index=False)
            print(f"  wrote {part.name}")
    parts = [clean / f"phm2010_c{c}.csv.gz" for c in sorted(CUTTERS)]
    if all(p.exists() for p in parts):
        F = pd.concat([pd.read_csv(p) for p in parts]).sort_values(["cutter", "cut"])
        F.to_csv(clean / "phm2010_features.csv.gz", index=False)
        print(F.groupby("cutter").size(), F.shape)
