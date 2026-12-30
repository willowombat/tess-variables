#!/usr/bin/env python3
"""
night_run.py  -  unattended overnight survey: runs pipeline.py on field after field until morning

Each night (started at 10 pm by the systemd timer, see README) it:
  - builds a grid of fields around your first one, nearest first, so the survey
    grows outward from RA 120, Dec -50
  - skips every field already in survey/fields_done.csv, so each night continues
    where the last one stopped
  - runs pipeline.py on the next field (screen -> shortlist -> pixel check -> characterize)
  - does not START a new field after --last-start (default 05:00); a field that is already
    running is always allowed to finish (optional --stop-at hh:mm sets a hard stop instead;
    a field stopped that way is retried the next night)
  - deletes each field's downloaded light curves afterwards, except for stars that passed
    (about a few hundred MB per field otherwise), unless --keep-cache
  - writes survey/NIGHT_<date>.txt in the morning: fields done, stars that passed,
    anything that failed
  - adds every star that passed to survey/all_passed.csv (one running list for the survey)

Usage:
  python night_run.py                      # what the timer runs
  python night_run.py --dry-run            # show the next fields it would do, run nothing
  python night_run.py --last-start 06:00   # keep starting fields until 6 am
"""

import argparse
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DONE_COLS = ["field", "ra", "dec", "started", "finished", "status", "minutes",
             "candidates", "shortlisted", "passed", "passed_tics"]


# --------------------------------------------------------------------------------------
# Field grid
# --------------------------------------------------------------------------------------

def field_grid(ra0, dec0, step, rings):
    """Fields on a grid of rows `step` deg apart in Dec, with the RA spacing widened by
    1/cos(dec) so neighbours are `step` deg apart on the sky. Sorted nearest-first."""
    fields = []
    for i in range(-rings, rings + 1):
        dec = round(dec0 + i * step, 3)
        if abs(dec) > 89:
            continue
        dra = step / max(math.cos(math.radians(dec)), 0.05)
        for j in range(-rings * 3, rings * 3 + 1):
            ra = round((ra0 + j * dra) % 360, 3)
            # angular distance from the start field
            d = math.degrees(math.acos(max(-1, min(1,
                math.sin(math.radians(dec)) * math.sin(math.radians(dec0)) +
                math.cos(math.radians(dec)) * math.cos(math.radians(dec0)) *
                math.cos(math.radians(ra - ra0))))))
            if d <= rings * step + 1e-6:
                fields.append((d, ra, dec))
    fields.sort()
    return [(ra, dec) for _, ra, dec in fields]


def field_name(ra, dec):
    return f"f_ra{ra:07.3f}_dec{dec:+07.3f}"


# --------------------------------------------------------------------------------------
# Bookkeeping
# --------------------------------------------------------------------------------------

def load_done(path):
    if path.exists():
        return pd.read_csv(path, dtype={"passed_tics": str})
    return pd.DataFrame(columns=DONE_COLS)


def append_row(path, row):
    df = load_done(path)
    df = df[df["field"] != row["field"]]           # replace an earlier timeout/failure
    new = pd.DataFrame([row], columns=DONE_COLS)
    df = new if df.empty else pd.concat([df, new], ignore_index=True)
    df.to_csv(path, index=False)


def deadline_today(hhmm, now):
    """The next occurrence of hh:mm after `now` (5:00 tomorrow when started at 22:00)."""
    h, m = map(int, hhmm.split(":"))
    t = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return t if t > now else t + timedelta(days=1)


# --------------------------------------------------------------------------------------
# One field
# --------------------------------------------------------------------------------------

def run_field(ra, dec, out, args, hard_stop):
    cmd = [sys.executable, "-u", str(HERE / "pipeline.py"),
           "--ra", str(ra), "--dec", str(dec), "--radius", str(args.radius),
           "--tmag-max", str(args.tmag_max), "--max-stars", str(args.max_stars),
           "--shortlist", str(args.shortlist), "--discoverer", args.discoverer,
           "--out", str(out), "--history", str(out.parent), "--history", str(HERE / "results")]
    if args.max_parallax:
        cmd += ["--max-parallax", str(args.max_parallax)]
    if not args.include_gaia_variables:
        cmd += ["--skip-gaia-variables"]
    if args.stack_min:
        cmd += ["--stack-min", str(args.stack_min)]
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "pipeline.log", "w")
    log.write(" ".join(cmd) + "\n\n")
    log.flush()
    # own process group, so a timeout stops the pipeline and the script it is running
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    logf = out / "pipeline.log"
    while p.poll() is None:
        now = time.time()
        quiet_min = (now - logf.stat().st_mtime) / 60
        why = None
        if hard_stop and datetime.now() >= hard_stop:
            why = f"{hard_stop:%H:%M} reached"
        elif args.stall_min and quiet_min >= args.stall_min:
            # a download or query hung (e.g. the network dropped): nothing written for a while
            why = f"stalled - no output for {quiet_min:.0f} min"
        elif args.field_max_min and (now - t0) / 60 >= args.field_max_min:
            why = f"still running after {args.field_max_min} min"
        if why:
            print(f"  {why} - stopping this field (it will be retried next night)", flush=True)
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            log.close()
            return "timeout" if why.endswith("reached") else "stalled"
        time.sleep(20)
    log.close()
    return "ok" if p.returncode == 0 else f"error {p.returncode}"


def summarize_field(out):
    n_cand = n_short = 0
    passed = []
    try:
        n_cand = len(pd.read_csv(out / "candidates.csv"))
    except Exception:
        pass
    try:
        s = pd.read_csv(out / "shortlist.csv")
        n_short = int((s["shortlist_reason"] == "SHORTLISTED").sum())
    except Exception:
        pass
    try:
        v = pd.read_csv(out / "vsx" / "vsx_submissions.csv", dtype={"TIC": str})
        passed = v.to_dict("records")
    except Exception:
        pass
    return n_cand, n_short, passed


def trim_cache(out, keep_tics):
    """Delete downloaded FITS except for stars that passed. Returns MB freed."""
    freed = 0
    for cache in (out / "cache", out / "pixel_checks" / "cache"):
        if not cache.exists():
            continue
        for f in cache.rglob("*"):
            if f.is_file() and not any(f"{int(t):016d}" in f.name or str(t) in f.name for t in keep_tics):
                freed += f.stat().st_size
                f.unlink()
        for d in sorted((x for x in cache.rglob("*") if x.is_dir()), reverse=True):
            try:
                d.rmdir()
            except OSError:
                pass
    return freed / 1e6


# --------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=str(HERE / "survey"), help="folder for all survey output")
    ap.add_argument("--start-ra", type=float, default=120.0)
    ap.add_argument("--start-dec", type=float, default=-50.0)
    ap.add_argument("--radius", type=float, default=0.25)
    ap.add_argument("--step", type=float, default=0.45,
                    help="spacing between field centres (deg); 0.45 with radius 0.25 leaves small gaps "
                         "between fields but almost no overlap")
    ap.add_argument("--rings", type=int, default=12, help="how far out the grid goes (rings x step deg)")
    ap.add_argument("--tmag-max", type=float, default=13.0)
    ap.add_argument("--max-stars", type=int, default=500)
    ap.add_argument("--max-parallax", type=float, default=2.0,
                    help="only stars beyond 1/parallax (default 2 mas = 500 pc, outside the TARS catalogue); "
                         "0 = all distances")
    ap.add_argument("--include-gaia-variables", action="store_true",
                    help="also search stars Gaia DR4 already flags VARIABLE (default: skip them, discovery mode)")
    ap.add_argument("--stack-min", type=float, default=25,
                    help="faint-signal lane: stacked-periodogram z-score threshold (0 = off)")
    ap.add_argument("--shortlist", type=int, default=10)
    ap.add_argument("--discoverer", default="W. O. Harris III")
    ap.add_argument("--last-start", default="05:00", help="don't start a new field after this time")
    ap.add_argument("--stop-at", default=None,
                    help="optional hard stop (hh:mm) for a running field; default: let it finish")
    ap.add_argument("--stall-min", type=float, default=15,
                    help="stop a field if its log has had no new output for this many minutes (0 = never)")
    ap.add_argument("--field-max-min", type=float, default=120,
                    help="stop a field that has run this many minutes in total (0 = never)")
    ap.add_argument("--max-fields", type=int, default=50)
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--skip-first", action="store_true", default=True,
                    help="treat the start field as done (you ran it by hand); on by default")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    base = Path(args.base)
    base.mkdir(parents=True, exist_ok=True)
    done_csv = base / "fields_done.csv"
    now = datetime.now()
    last_start = deadline_today(args.last_start, now)
    hard_stop = deadline_today(args.stop_at, now) if args.stop_at else None
    if hard_stop and last_start > hard_stop:         # e.g. started at 04:00: last_start is tomorrow
        last_start = hard_stop

    done = load_done(done_csv)
    finished = set(done.loc[done["status"] == "ok", "field"])
    grid = field_grid(args.start_ra, args.start_dec, args.step, args.rings)
    if args.skip_first:
        finished.add(field_name(*grid[0]))
    todo = [(ra, dec) for ra, dec in grid if field_name(ra, dec) not in finished]

    print(f"{now:%Y-%m-%d %H:%M}  TESS overnight survey")
    print(f"  {len(finished)} fields done, {len(todo)} to go; no new field after {last_start:%H:%M}"
          + (f", hard stop {hard_stop:%H:%M}" if hard_stop else ", the last field is allowed to finish"))
    if args.dry_run:
        print("  next fields:")
        for ra, dec in todo[:10]:
            print(f"    {field_name(ra, dec)}   RA {ra:.3f}  Dec {dec:+.3f}")
        return

    night = []
    for ra, dec in todo[:args.max_fields]:
        if datetime.now() >= last_start:
            print(f"\n{datetime.now():%H:%M}  past {last_start:%H:%M}, not starting another field.")
            break
        name = field_name(ra, dec)
        out = base / name
        t0 = datetime.now()
        print(f"\n{t0:%H:%M}  {name}  (RA {ra:.3f}, Dec {dec:+.3f})", flush=True)
        status = run_field(ra, dec, out, args, hard_stop)
        mins = (datetime.now() - t0).total_seconds() / 60
        n_cand, n_short, passed = summarize_field(out)
        tics = [str(p["TIC"]) for p in passed]
        print(f"  {status}, {mins:.0f} min: {n_cand} candidates, {n_short} shortlisted, "
              f"{len(passed)} passed {' '.join(tics)}", flush=True)
        if status not in ("timeout", "stalled") and not args.keep_cache:
            print(f"  cache trimmed: {trim_cache(out, tics):.0f} MB freed", flush=True)
        row = dict(field=name, ra=ra, dec=dec, started=f"{t0:%Y-%m-%d %H:%M}",
                   finished=f"{datetime.now():%Y-%m-%d %H:%M}", status=status, minutes=round(mins, 1),
                   candidates=n_cand, shortlisted=n_short, passed=len(passed), passed_tics=" ".join(tics))
        append_row(done_csv, row)
        night.append((row, passed))
        if passed:
            allp = base / "all_passed.csv"
            new = pd.DataFrame(passed).assign(field=name, found=f"{t0:%Y-%m-%d}")
            if allp.exists():
                new = pd.concat([pd.read_csv(allp, dtype={"TIC": str}), new], ignore_index=True)
                new = new.drop_duplicates("TIC", keep="first")
            new.to_csv(allp, index=False)
        if status == "timeout":
            break

    # morning summary
    L = [f"TESS overnight survey - night of {now:%Y-%m-%d}", ""]
    if not night:
        L.append("No fields were run.")
    for row, passed in night:
        L.append(f"{row['field']}  {row['status']:10s} {row['minutes']:5.0f} min  "
                 f"{row['candidates']} candidates, {row['shortlisted']} shortlisted, {row['passed']} passed")
        for p in passed:
            q = str(p.get("Quality", "OK"))
            g = str(p.get("Gaia DR4", "") or "")
            tag = ("check" if q != "OK" else "GAIA?" if "NOT CHECKED" in g else "NBR? " if g.startswith("NEIGHBOUR")
                   else "POSS?" if "POSSIBLE" in g else "P/T? " if g.startswith("Gaia DR4") else "NEW? ")
            L.append(f"    {tag} TIC {p['TIC']}  type {p['Suggested type']}  P = {p['Period (d)']} d  "
                     f"{p['Max mag']}-{p['Min mag']} TESS mag   -> {row['field']}/vsx/")
            if q != "OK":
                L.append(f"          {q}")
            if g.startswith(("Gaia DR4", "NEIGHBOUR")):
                L.append(f"          {g}")
        rf = base / row["field"] / "pixel_retry.csv"
        if rf.exists():
            for t in pd.read_csv(rf, dtype={"tic": str})["tic"]:
                L.append(f"    RETRY TIC {t}  pixel check could not run (no TESSCut data) - not rejected, check again")
    n_pass = sum(r["passed"] for r, _ in night)
    d_all = load_done(done_csv)
    n_ok = int((d_all["status"] == "ok").sum())
    L += ["", f"{len(night)} fields, {n_pass} stars passed the pixel check.",
          f"Survey so far: {n_ok} fields done. "
          f"All passed stars: {base / 'all_passed.csv'}",
          "NEW? = not in any catalogue checked; POSS? = Gaia DR4 calls it only a POSSIBLE variable;",
          "NBR? = a Gaia DR4 variable within 21\" (same TESS pixel), or one about as bright or brighter within 45\",",
          "       may be the real source;",
          "GAIA? = the Gaia DR4 archive could not be reached, so it may already be a known variable;",
          "P/T? = Gaia DR4 flags it VARIABLE but gives no class or matching period,",
          "so our period/type would be the first. Each still needs the VizieR + SciX/ADS check and a look at its plot."]
    summary = base / f"NIGHT_{now:%Y-%m-%d}.txt"
    if 6 <= now.hour < 18:                       # a daytime run: don't let tonight's summary overwrite it
        summary = base / f"DAY_{now:%Y-%m-%d}.txt"
    summary.write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L))


if __name__ == "__main__":
    main()
