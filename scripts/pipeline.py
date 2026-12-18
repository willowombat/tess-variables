#!/usr/bin/env python3
"""
pipeline.py  -  run the whole TESS variable-star search on one field, start to finish

  1. screen        tess_variable_screen.py  downloads light curves, finds periodic signals,
                                            rejects systematics and known variables
  2. shortlist     picks the candidates worth a closer look (rules below)
  3. pixel check   pixel_check.py           confirms the signal comes from the star itself,
                                            not a neighbour
  4. characterize  characterize.py          VSX-ready numbers, spreadsheet and plots for
                                            the stars that pass
  5. report        <out>/REPORT.txt         what was found, what was rejected and why

Shortlist rules (from what we learned on the first field):
  - none of the systematics flags: common_period, orbit_alias, long_period
    (shared_period and bright_neighbor are allowed - both real candidates had them)
  - period seen in at least --min-agree sectors (default 2)
  - top --shortlist by priority (default 10)
Pixel-check pass: at least one sector ON TARGET and no sector OFF TARGET.

Usage (Spyder):
  %run pipeline.py --ra 120.6 --dec -50 --radius 0.25 --tmag-max 13 --max-stars 500 --out results_f2
  %run pipeline.py --out results_f2 --skip-screen      # redo steps 2-5 on an existing screen
  %run pipeline.py --selftest                          # no network: checks the plumbing

Every step's output stays in --out: screening files at the top, pixel_checks/, vsx/ and REPORT.txt.
If a step fails, the report says which, and the earlier steps' results are kept.
"""

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SYSTEMATIC = {"common_period", "orbit_alias", "long_period"}


def run(step, script, args):
    """Run one of the scripts with the same Python (so Spyder's venv is used), streaming output."""
    cmd = [sys.executable, "-u", str(HERE / script)] + [str(a) for a in args]
    print(f"\n{'=' * 78}\n STEP: {step}\n {' '.join(cmd)}\n{'=' * 78}", flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail = []
    for line in p.stdout:
        print(line, end="", flush=True)
        tail = (tail + [line.rstrip()])[-15:]
    p.wait()
    mins = (time.time() - t0) / 60
    ok = p.returncode == 0
    print(f"\n--- {step}: {'done' if ok else 'FAILED'} in {mins:.1f} min", flush=True)
    return ok, mins, tail


def shortlist(cand, n, min_agree):
    d = cand.copy()
    d["flags"] = d["flags"].fillna("")
    d["sectors_agree"] = pd.to_numeric(d.get("sectors_agree", 0), errors="coerce").fillna(0)
    flagset = d["flags"].apply(lambda s: set(f for f in s.split(",") if f))
    bad = flagset.apply(lambda f: bool(f & SYSTEMATIC))
    weak = d["sectors_agree"] < min_agree
    d["shortlist_reason"] = ""
    d.loc[bad, "shortlist_reason"] = "systematics flag: " + flagset[bad].apply(lambda f: ",".join(sorted(f & SYSTEMATIC)))
    d.loc[~bad & weak, "shortlist_reason"] = d["sectors_agree"].astype(int).astype(str) + \
        f" sectors agree (need {min_agree})"
    keep = d[~bad & ~weak].sort_values("priority", ascending=False)
    picked = keep.head(n)
    d.loc[keep.index[n:], "shortlist_reason"] = f"below top {n} by priority"
    d.loc[picked.index, "shortlist_reason"] = "SHORTLISTED"
    return picked, d


def pixel_verdicts(summary_csv, tics):
    out = {}
    try:
        s = pd.read_csv(summary_csv, dtype={"tic": str})
    except Exception:
        s = pd.DataFrame(columns=["tic", "verdict", "sector", "period_d"])
    for t in tics:
        r = s[s["tic"] == str(t)]
        on = r["verdict"].str.startswith("ON TARGET").sum()
        off = r["verdict"].str.startswith("OFF TARGET").sum()
        if on and not off:
            v = "PASS"
        elif off:
            v = "FAIL"
        else:
            v = "NO DATA"
        detail = "; ".join(f"s{int(x.sector)}: {x.verdict.split(':')[0]} (P {x.period_d:.4f} d)" for x in r.itertuples())
        out[str(t)] = (v, detail or "no usable cutouts")
    return out


def write_report(out, args, steps, cand=None, table=None, verdicts=None, char=None):
    L = [f"TESS variable-star pipeline report   {datetime.now():%Y-%m-%d %H:%M}",
         f"Field: RA {args.ra}  Dec {args.dec}  radius {args.radius} deg  Tmag <= {args.tmag_max}"
         if args.ra is not None else "Field: (existing screen re-used)", ""]
    L.append("Steps:")
    for name, ok, mins in steps:
        L.append(f"  {'OK    ' if ok else 'FAILED'} {name:13s} {mins:5.1f} min")
    summ = out / "summary.txt"
    if summ.exists():
        L += ["", "Screening summary:"] + ["  " + l for l in summ.read_text().splitlines()]
    if table is not None:
        L += ["", "Shortlist (candidates.csv -> pixel check):"]
        for r in table[table["shortlist_reason"] == "SHORTLISTED"].itertuples():
            v, det = verdicts.get(str(r.tic), ("not run", "")) if verdicts else ("not run", "")
            L.append(f"  TIC {r.tic:>10s}  P {r.best_period_d:8.4f} d  {r.ls_amp_ppt:6.2f} ppt  "
                     f"agree {int(r.sectors_agree)}  ->  pixel {v}")
            if det:
                L.append(f"                  {det}")
        rej = table[table["shortlist_reason"] != "SHORTLISTED"]["shortlist_reason"]
        rej = rej.str.replace(r":.*", "", regex=True).replace(r"^\d+ sectors agree.*", "too few sectors agree",
                                                                 regex=True).value_counts()
        L += ["", "Not shortlisted:"] + [f"  {n:3d}  {why}" for why, n in rej.items()]
    if char is not None and len(char):
        L += ["", "PASSED - characterized (vsx/vsx_submissions.csv):"]
        for _, r in char.iterrows():
            L.append(f"  TIC {r['TIC']}: type {r['Suggested type']}, P = {r['Period (d)']} d, "
                     f"{r['Max mag']}-{r['Min mag']} TESS mag, epoch BJD {r['Epoch of max (BJD)']}")
        L += ["", "Before submitting any of these: VizieR all-catalogue check and a SciX/ADS search",
              "(see README), then look at each vsx/TIC*_vsx.png by eye."]
    elif verdicts is not None:
        n_pass = sum(v == "PASS" for v, _ in verdicts.values())
        L += ["", "No candidate passed the pixel check in this field." if not n_pass else
              f"{n_pass} passed the pixel check but none were characterized (see the characterize step above)."]
    (out / "REPORT.txt").write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L))
    print(f"\nReport saved: {(out / 'REPORT.txt').resolve()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ra", type=float)
    ap.add_argument("--dec", type=float)
    ap.add_argument("--radius", type=float, default=0.25)
    ap.add_argument("--tmag-max", type=float, default=13.0)
    ap.add_argument("--max-stars", type=int, default=500)
    ap.add_argument("--out", default="results")
    ap.add_argument("--shortlist", type=int, default=10, help="how many candidates to pixel-check")
    ap.add_argument("--min-agree", type=int, default=2, help="sectors that must agree on the period")
    ap.add_argument("--discoverer", default="W. O. Harris III")
    ap.add_argument("--skip-screen", action="store_true", help="re-use an existing screen in --out")
    ap.add_argument("--selftest", action="store_true", help="no network: run all steps on synthetic data")
    args = ap.parse_args()

    if args.selftest:
        args.min_agree = 1          # synthetic stars have a single sector
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    steps = []

    # 1. screen
    if args.selftest:
        ok, mins, _ = run("screen", "tess_variable_screen.py", ["--selftest", "--out", out])
        steps.append(("screen", ok, mins))
    elif not args.skip_screen:
        if args.ra is None or args.dec is None:
            ap.error("give --ra and --dec (or --skip-screen to re-use an existing screen)")
        ok, mins, _ = run("screen", "tess_variable_screen.py",
                          ["--ra", args.ra, "--dec", args.dec, "--radius", args.radius,
                           "--tmag-max", args.tmag_max, "--max-stars", args.max_stars, "--out", out])
        steps.append(("screen", ok, mins))
        if not ok:
            write_report(out, args, steps)
            return
    cand_csv = out / "candidates.csv"
    if not cand_csv.exists():
        print(f"No {cand_csv} - nothing to do.")
        write_report(out, args, steps)
        return

    # 2. shortlist
    cand = pd.read_csv(cand_csv, dtype={"tic": str})
    picked, table = shortlist(cand, args.shortlist, args.min_agree)
    table.to_csv(out / "shortlist.csv", index=False)
    print(f"\nShortlisted {len(picked)} of {len(cand)} candidates: {', '.join(picked['tic'])}")
    if picked.empty:
        steps.append(("shortlist", True, 0))
        write_report(out, args, steps, cand, table, {})
        return

    # 3. pixel check
    if args.selftest:
        verdicts = {t: ("PASS", "selftest: pixel check skipped (needs TESSCut)") for t in picked["tic"]}
        steps.append(("pixel check", True, 0))
    else:
        pc = out / "pixel_checks"
        ok, mins, _ = run("pixel check", "pixel_check.py",
                          ["--candidates", cand_csv, "--tics", *picked["tic"], "--out", pc])
        steps.append(("pixel check", ok, mins))
        verdicts = pixel_verdicts(pc / "summary.csv", picked["tic"])
    passed = [t for t, (v, _) in verdicts.items() if v == "PASS"]
    print(f"\nPassed pixel check: {', '.join(passed) or 'none'}")

    # 4. characterize
    char = None
    if passed and args.selftest:
        print("\nselftest: characterize skipped (synthetic stars have no cached FITS; "
              "characterize.py --selftest tests that step on its own)")
        steps.append(("characterize", True, 0))
    elif passed:
        ok, mins, _ = run("characterize", "characterize.py",
                          ["--results", out, "--tics", *passed, "--discoverer", args.discoverer])
        steps.append(("characterize", ok, mins))
        f = out / "vsx" / "vsx_submissions.csv"
        if ok and f.exists():
            char = pd.read_csv(f, dtype={"TIC": str})

    # 5. report
    write_report(out, args, steps, cand, table, verdicts, char)


if __name__ == "__main__":
    main()
