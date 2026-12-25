# -*- coding: utf-8 -*-
"""Download and unpack the open data and predictions published with this repository (GitHub Release assets).

python get_open_data.py            # core data (~140 MB) + predictions (~55 MB)
python get_open_data.py --all      # also the raw JEPX bid curves and market-splitting files (~460 MB)

Files are unpacked into this folder (experiments/data/, experiments/out_*). SHA-256 checksums are verified.
Data that may not be redistributed (TSO area supply-demand actuals, HJKS outages, imbalance prices, JKM) is NOT included;
see README.md, section "Data you have to fetch yourself"."""
import argparse, hashlib, os, sys, urllib.request, zipfile

TAG = "open-data-2026-12-25"
BASE = f"https://github.com/HouMianbaoGitHub/jepx-forecast/releases/download/{TAG}/"
ASSETS = {
    "jepx_open_data_core.zip": "e86b96c3cb32b7e0718aee0c3db76228cb404ba069f444e3f7e8345ddfbe4993",
    "jepx_predictions.zip": "bb044439f1d99c6564811204ce49090eee422c850f01d0f56662738b001090f2",
    "jepx_open_data_bidcurves.zip": "664c264f9d2928284d8f22d207ce3990a79f0660aefed7365b2cd47df248e894",
}
ap = argparse.ArgumentParser(); ap.add_argument("--all", action="store_true"); args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
names = list(ASSETS) if args.all else list(ASSETS)[:2]
for n in names:
    p = os.path.join(HERE, n)
    if not os.path.exists(p):
        print("download", BASE + n, flush=True)
        urllib.request.urlretrieve(BASE + n, p + ".part"); os.replace(p + ".part", p)
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    if h != ASSETS[n]: sys.exit(f"checksum mismatch for {n}: delete it and run again")
    with zipfile.ZipFile(p) as z: z.extractall(HERE)
    print("unpacked", n, flush=True)
print("done. Next: fetch the restricted data (README.md) or run experiments that do not need it.")
