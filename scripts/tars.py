#!/usr/bin/env python3
"""
tars.py  -  local lookup in the TESS All-Sky Rotation Survey (TARS) catalogue

TARS (Boyle, Bouma & Mann 2026, arXiv:2603.05586; data: doi:10.5281/zenodo.19917941) lists
TESS periods for ~1 million stars with T < 16 and Gaia DR2 parallax > 2 mas (d < 500 pc).
It is not in VizieR/SIMBAD yet, so the usual catalogue checks miss it. Our first two
"discoveries" turned out to be in it.

One-time setup (downloads 136 MB once, keeps a ~15 MB lookup file):
  ~/tess-env/bin/python tars.py --download

Check stars by hand:
  ~/tess-env/bin/python tars.py --tics 238270031 269477297

pipeline.py uses lookup() automatically when the lookup file exists.
"""

import argparse
import sys
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TARS_DIR = HERE / "tars"
ZIP = TARS_DIR / "tars_table_2.csv.zip"
LOOKUP = TARS_DIR / "tars_lookup.csv.gz"
URL = "https://zenodo.org/api/records/19917941/files/tars_table_2.csv.zip/content"
COLS = ["TICID", "adopted_period", "adopted_period_unc", "median_amplitude", "n_secs",
        "flag_multiple_periods", "flag_possible_binary", "flag_doubled_period"]


def download():
    TARS_DIR.mkdir(exist_ok=True)
    if not ZIP.exists():
        print(f"Downloading TARS table 2 (136 MB) to {ZIP} ...", flush=True)
        tmp = ZIP.with_suffix(".part")
        with urllib.request.urlopen(URL) as r, open(tmp, "wb") as f:
            got = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                print(f"\r  {got / 1e6:.0f} MB", end="", flush=True)
        tmp.rename(ZIP)
        print()
    build()


def build():
    print("Building the lookup file ...", flush=True)
    df = pd.read_csv(ZIP, usecols=COLS, dtype={"TICID": str})
    df.to_csv(LOOKUP, index=False, compression="gzip")
    print(f"  {len(df):,} stars -> {LOOKUP} ({LOOKUP.stat().st_size / 1e6:.0f} MB). "
          f"You can delete {ZIP.name} now if you like.")


_cache = None


def lookup():
    """DataFrame indexed by TIC (str), or None if the lookup file hasn't been made yet."""
    global _cache
    if _cache is None:
        if not LOOKUP.exists():
            if ZIP.exists():
                build()
            else:
                return None
        _cache = pd.read_csv(LOOKUP, dtype={"TICID": str}).set_index("TICID")
    return _cache


def same_period(p, p_tars, tol=0.05):
    return any(abs(p - p_tars * k) / (p_tars * k) < tol for k in (1, 2, 0.5))


def check(tic, period=None):
    """'' if not in TARS; 'in_TARS' if listed at the same period (or 2x / 0.5x);
    'TARS_other_period' if listed at a different period (could still be a new signal)."""
    t = lookup()
    if t is None or str(tic) not in t.index:
        return ""
    if period is None:
        return "in_TARS"
    pt = t.loc[str(tic), "adopted_period"]
    if isinstance(pt, pd.Series):
        pt = pt.iloc[0]
    return "in_TARS" if same_period(float(period), float(pt)) else "TARS_other_period"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--tics", nargs="*")
    a = ap.parse_args()
    if a.download:
        download()
    if a.tics:
        t = lookup()
        if t is None:
            sys.exit("No TARS lookup yet - run with --download first.")
        for tic in a.tics:
            if tic in t.index:
                r = t.loc[tic]
                print(f"TIC {tic}: IN TARS  P = {r.adopted_period} +/- {r.adopted_period_unc} d, "
                      f"{int(r.n_secs)} sectors, median amplitude {r.median_amplitude}")
            else:
                print(f"TIC {tic}: not in TARS")


if __name__ == "__main__":
    main()
