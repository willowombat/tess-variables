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

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tars  # noqa: E402
SYSTEMATIC = {"common_period", "orbit_alias", "long_period", "repeat_period", "in_TARS", "bright_contaminant",
              "in_TESS_lit", "in_GaiaDR4", "known_neighbour"}

# TESS-era variability catalogues that VSX / Gaia / ASAS-SN don't cover yet. Each caught stars
# that the screen's catalogue check passed as "possibly new" (Dec 2026).
TESS_LIT = [
    ("J/A+A/703/A240", "Kliapets+2025 TESS pulsators (hybrid / p-mode / g-mode)"),
    ("J/ApJS/258/16", "Prsa+2022 TESS eclipsing binaries"),
    ("J/MNRAS/522/29/table3", "Green+2023 TESS ellipsoidal candidates"),
    ("J/ApJS/268/4", "Fetherolf+2023 TESS variability"),
    # only the eclipsing-binary table (69k rows), not the 3.3-million-star full sample
    ("J/A+A/691/A242/obaf-eb1", "IJspeert+2024 TESS OBAF eclipsing binaries"),
]
TESS_LIT_RADIUS_AS = 21.0


def flag_tess_literature(cand, ra, dec, radius_deg):
    """Bulk-download each TESS literature catalogue for the field and flag candidates within one
    TESS pixel of a listed star ('in_TESS_lit', dropped like a known variable). Returns
    (cand, note); if a query fails the note says so and nothing is flagged for that catalogue."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    import tess_variable_screen as tvs
    cand = cand.copy()
    cand["tess_lit"] = ""
    if ra is None or "ra" not in cand:
        return cand, "not checked (no field centre)"
    c0 = SkyCoord(ra * u.deg, dec * u.deg)
    sc = SkyCoord(cand["ra"].values * u.deg, cand["dec"].values * u.deg)
    notes, failed = [], []
    for cat, label in TESS_LIT:
        res = tvs.viz_query(cat, c0, (radius_deg + 0.02) * u.deg, columns=("_RAJ2000", "_DEJ2000"),
                            row_limit=-1, timeout=120)
        if res is None:
            failed.append(cat)
            continue
        n = 0
        for t in res:
            if "_RAJ2000" not in t.colnames or len(t) == 0:
                continue
            kc = SkyCoord(t["_RAJ2000"].data.astype(float) * u.deg, t["_DEJ2000"].data.astype(float) * u.deg)
            idx, sep, _ = sc.match_to_catalog_sky(kc)
            hit = sep.arcsec <= TESS_LIT_RADIUS_AS
            for i in hit.nonzero()[0]:
                if label not in cand.iat[i, cand.columns.get_loc("tess_lit")]:
                    cand.iat[i, cand.columns.get_loc("tess_lit")] = (cand.iat[i, cand.columns.get_loc("tess_lit")] + "; " + label).strip("; ")
                    n += 1
        notes.append(f"{label.split()[0]}: {n}")
    f0 = cand["flags"].fillna("")
    cand["flags"] = [(f + ",in_TESS_lit").strip(",") if tl else f for f, tl in zip(f0, cand["tess_lit"])]
    note = "matches - " + ", ".join(notes)
    if failed:
        note += f"; QUERY FAILED for {', '.join(failed)} (not checked)"
    return cand, note
# Gaia DR4 (released 2 Dec 2026) flags many stars VARIABLE. Not in VizieR/SIMBAD yet, so query
# the ESA Gaia archive directly. A star Gaia already CLASSIFIED, or gave the same period, is
# dropped ('in_GaiaDR4'). A star Gaia only flagged VARIABLE (no class, no matching period) is
# kept: our period/type would be the first published, but it is not a new variable.
GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
GAIA_MATCH_AS = 3.0
GAIA_NEIGHBOUR_AS = 21.0
BRIGHT_NBR_AS = 45.0           # beyond one pixel, flag only Gaia variables at least this close...
BRIGHT_NBR_DMAG = 1.0          # ...and no more than this many mag fainter than the target (G ~ Tmag + 0.5)


def gaia_dr4_variables(ra, dec, radius_deg, gmax=17.0, timeout=180):
    """All Gaia DR4 sources flagged VARIABLE or POSSIBLE in the field, with class and any period.
    None on failure."""
    import io
    import requests
    q = f"""SELECT g.source_id, g.ra, g.dec, g.phot_g_mean_mag, g.phot_variable_flag AS gflag,
       c.classifier_best_class_name AS gclass,
       r.best_rotation_period AS grot, e.frequency AS geb_freq
FROM gaiadr4.gaia_source AS g
LEFT JOIN gaiadr4.vari_classifier_result AS c ON c.source_id = g.source_id
LEFT JOIN gaiadr4.vari_rotation_modulation AS r ON r.source_id = g.source_id
LEFT JOIN gaiadr4.vari_eclipsing_binary AS e ON e.source_id = g.source_id
WHERE g.phot_variable_flag IN ('VARIABLE', 'POSSIBLE') AND g.phot_g_mean_mag < {gmax}
  AND 1 = CONTAINS(POINT(g.ra, g.dec), CIRCLE({ra}, {dec}, {radius_deg + 0.02}))"""
    for attempt in range(3):                      # the archive returns 503s at busy times
        try:
            r = requests.post(GAIA_TAP, data=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q),
                              timeout=timeout)
            r.raise_for_status()
            return pd.read_csv(io.StringIO(r.text), dtype={"source_id": str})
        except Exception as e:  # noqa: BLE001
            print(f"Gaia DR4 query failed (attempt {attempt + 1}/3): {e}")
            if attempt < 2:
                time.sleep(60 * (attempt + 1))
    return None



def _gaia_neighbour_note(gv, d, tmag):
    """Note on a Gaia DR4 VARIABLE star that could be the real source, or ''.
    Within one TESS pixel (21") any VARIABLE star counts; 21-45" only one about as bright as the target or brighter."""
    nb = gv[(d > GAIA_MATCH_AS) & (d <= GAIA_NEIGHBOUR_AS) & (gv["gflag"] == "VARIABLE")]
    if len(nb):
        k = d[nb.index].idxmin()
        return (f"NEIGHBOUR: Gaia DR4 VARIABLE star {d[k]:.0f}\" away (G {gv.loc[k, 'phot_g_mean_mag']:.1f}),"
                " inside the same TESS pixel - it may be the real source")
    g_lim = (tmag + 0.5 + BRIGHT_NBR_DMAG) if pd.notna(tmag) else 99
    nb = gv[(d > GAIA_NEIGHBOUR_AS) & (d <= BRIGHT_NBR_AS) & (gv["gflag"] == "VARIABLE")
            & (gv["phot_g_mean_mag"] <= g_lim)]
    if len(nb):
        k = d[nb.index].idxmin()
        cls = gv.loc[k, "gclass"] if "gclass" in gv and pd.notna(gv.loc[k, "gclass"]) else ""
        return (f"NEIGHBOUR: Gaia DR4 VARIABLE star {d[k]:.0f}\" away (G {gv.loc[k, 'phot_g_mean_mag']:.1f}"
                f"{', class ' + cls if cls else ''}), about as bright as the target or brighter - it may be the "
                "real source")
    return ""

def flag_gaia_dr4(cand, ra, dec, radius_deg, gv=None):
    """Adds a 'gaia_dr4' note per candidate; flags 'in_GaiaDR4' if Gaia already classified it or
    measured the same period. Returns (cand, note). gv: pre-fetched table (for the self-test)."""
    cand = cand.copy()
    cand["gaia_dr4"] = ""
    if ra is None or "ra" not in cand:
        return cand, "not checked (no field centre)"
    if gv is None:
        gv = gaia_dr4_variables(ra, dec, radius_deg)
    if isinstance(gv, str):          # caller already tried and the query failed
        gv = None
    if gv is None:
        # tag every candidate, so the night summary shows GAIA? instead of a misleading NEW?
        cand["gaia_dr4"] = "Gaia DR4 NOT CHECKED (archive error) - check before calling it new"
        return cand, "QUERY FAILED (not checked)"
    n_known = n_flag = n_poss = n_nb = 0
    flags = list(cand["flags"].fillna(""))
    if "gflag" not in gv:
        gv = gv.assign(gflag="VARIABLE")
    for i, r in enumerate(cand.itertuples()):
        if not len(gv):
            break
        d = 3600 * np.hypot((gv["ra"] - r.ra) * np.cos(np.radians(r.dec)), gv["dec"] - r.dec)
        j = int(np.argmin(d))
        nbn = _gaia_neighbour_note(gv, d, getattr(r, "Tmag", np.nan))
        if d.iloc[j] > GAIA_MATCH_AS:
            # not variable in Gaia itself: is there a Gaia variable that could be the source?
            if nbn:
                cand.iat[i, cand.columns.get_loc("gaia_dr4")] = nbn
                n_nb += 1
            continue
        g = gv.iloc[j]
        if g["gflag"] == "POSSIBLE":
            note = f"Gaia DR4 {g['source_id']}: POSSIBLE variable only (not confirmed or classified by Gaia)"
            if nbn:   # a confirmed Gaia variable nearby is the likelier source (TIC 238759503, 29 Dec 2026)
                note = nbn + "; the target itself is " + note
                n_nb += 1
            else:
                n_poss += 1
            cand.iat[i, cand.columns.get_loc("gaia_dr4")] = note
            continue
        periods = [x for x in (g["grot"], 1 / g["geb_freq"] if pd.notna(g["geb_freq"]) and g["geb_freq"] else np.nan)
                   if pd.notna(x)]
        same = any(_same_period(r.best_period_d, p) for p in periods)
        bits = ["VARIABLE"]
        if pd.notna(g["gclass"]):
            bits.append(f"class {g['gclass']}")
        if pd.notna(g["grot"]):
            bits.append(f"rotation {g['grot']:.4f} d")
        if pd.notna(g["geb_freq"]) and g["geb_freq"]:
            bits.append(f"EB {1 / g['geb_freq']:.4f} d")
        note = "Gaia DR4 " + g["source_id"] + ": " + ", ".join(bits)
        if pd.notna(g["gclass"]) or same:
            flags[i] = (flags[i] + ",in_GaiaDR4").strip(",")
            n_known += 1
        else:
            note += " (no class, no matching period: our period/type would be first)"
            n_flag += 1
            if nbn:
                note = nbn + "; the target itself is " + note
        cand.iat[i, cand.columns.get_loc("gaia_dr4")] = note
    cand["flags"] = flags
    return cand, (f"{(gv['gflag'] == 'VARIABLE').sum()} VARIABLE + {(gv['gflag'] == 'POSSIBLE').sum()} POSSIBLE "
                  f"sources in field; {n_known} candidate(s) already classified or same period (dropped); "
                  f"{n_flag} VARIABLE only, {n_poss} POSSIBLE only, {n_nb} with a Gaia variable neighbour (kept)")


# A catalogued variable a few TESS pixels away can leak its signal into the target's light curve
# (TIC 269334010, 27 Dec 2026: a VSX/Gaia DR3 eclipsing binary 47" away, same 4.24 d period).
# Any catalogued variable within KNOWN_NBR_AS whose period matches the candidate's (or 2x / 0.5x)
# within KNOWN_NBR_TOL is taken to be the real source ('known_neighbour', dropped like a known variable).
KNOWN_NBR_AS = 90.0
KNOWN_NBR_MIN_AS = 2.0          # closer than this it is the star itself
KNOWN_NBR_TOL = 0.01
KNOWN_NBR_CATS = [               # (VizieR table, label, name column, period column, column holds a frequency)
    ("B/vsx/vsx", "VSX", "Name", "Period", False),
    ("I/358/veb", "Gaia DR3 EB", "Source", "Freq", True),
    ("II/366/catalog", "ASAS-SN", "ID", "Per", False),
]


def _period_match(p, q, tol=KNOWN_NBR_TOL):
    """'' if no match, else '1x', '2x' or '0.5x' (q relative to p)."""
    if not (p and q) or not (np.isfinite(p) and np.isfinite(q)) or p <= 0 or q <= 0:
        return ""
    for k, lab in ((1, "1x"), (2, "2x"), (0.5, "0.5x")):
        if abs(q / (p * k) - 1) < tol:
            return lab
    return ""


def known_variable_periods(ra, dec, radius_deg, gv=None):
    """Every catalogued variable with a period in the field (+ margin): DataFrame (ra, dec, label, period).
    gv: the Gaia DR4 VARIABLE/POSSIBLE table, if already fetched. Returns (table, failed_catalogues)."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    import tess_variable_screen as tvs
    c0 = SkyCoord(ra * u.deg, dec * u.deg)
    rows, failed = [], []
    for cat, label, ncol, pcol, is_freq in KNOWN_NBR_CATS:
        res = tvs.viz_query(cat, c0, (radius_deg + KNOWN_NBR_AS / 3600 + 0.02) * u.deg,
                            columns=("**", "_RAJ2000", "_DEJ2000"), row_limit=-1, timeout=120)
        if res is None:
            failed.append(label)
            continue
        for t in res:
            cols = t.colnames
            pc = pcol if pcol in cols else ("Period" if "Period" in cols else None)
            if pc is None or "_RAJ2000" not in cols:
                continue
            for r in t:
                try:
                    v = float(r[pc])
                except (TypeError, ValueError):
                    continue
                if not np.isfinite(v) or v <= 0:
                    continue
                per = 1 / v if is_freq else v
                name = str(r[ncol]).strip() if ncol in cols else ""
                rows.append(dict(ra=float(r["_RAJ2000"]), dec=float(r["_DEJ2000"]), period=per,
                                 label=f"{label} {name}".strip()))
    if gv is not None and len(gv):
        for g in gv.itertuples():
            for per, kind in ((getattr(g, "grot", np.nan), "rotation"),
                              (1 / g.geb_freq if pd.notna(getattr(g, "geb_freq", np.nan)) and g.geb_freq else np.nan, "EB")):
                if pd.notna(per) and per > 0:
                    rows.append(dict(ra=g.ra, dec=g.dec, period=float(per), label=f"Gaia DR4 {g.source_id} ({kind})"))
    return pd.DataFrame(rows, columns=["ra", "dec", "period", "label"]), failed


def flag_known_neighbours(cand, known):
    """Flag candidates with a catalogued variable 2"-90" away at the same period (or 2x / 0.5x).
    Adds a 'known_nbr' note; returns (cand, number flagged)."""
    cand = cand.copy()
    cand["known_nbr"] = ""
    if known is None or known.empty or "ra" not in cand:
        return cand, 0
    flags = list(cand["flags"].fillna(""))
    n = 0
    for i, r in enumerate(cand.itertuples()):
        if pd.isna(r.ra) or pd.isna(r.best_period_d):
            continue
        d = 3600 * np.hypot((known["ra"] - r.ra) * np.cos(np.radians(r.dec)), known["dec"] - r.dec)
        near = known[(d > KNOWN_NBR_MIN_AS) & (d <= KNOWN_NBR_AS)]
        hits = []
        for k, kv in near.iterrows():
            m = _period_match(r.best_period_d, kv["period"])
            if m:
                hits.append((d[k], f"{kv['label']} {d[k]:.0f}\" away, P = {kv['period']:.5g} d ({m} ours)"))
        if hits:
            hits.sort()
            cand.iat[i, cand.columns.get_loc("known_nbr")] = "; ".join(h for _, h in hits[:3])
            flags[i] = (flags[i] + ",known_neighbour").strip(",")
            n += 1
    cand["flags"] = flags
    return cand, n


CONTAMINANT_DMAG = 4.0        # a neighbour this many mag brighter (within the screen's 3-pixel search) swamps the target
BLEND_SEP_AS = 21.0            # two passed stars closer than one TESS pixel with the same period = one system


def flag_bright_contaminants(cand):
    """'G=4.6 at 57" (target G=12.3)' -> flag stars with a neighbour >= CONTAMINANT_DMAG mag brighter.
    Its scattered light and saturation bleed can imprint large fake signals on the target."""
    import re
    cand = cand.copy()
    out = []
    for r in cand.itertuples():
        m = re.match(r'G=([\d.]+) at (\d+)" \(target G=([\d.]+)\)', str(getattr(r, "brightest_neighbor", "")))
        out.append(bool(m) and float(m.group(3)) - float(m.group(1)) >= CONTAMINANT_DMAG)
    f0 = cand["flags"].fillna("")
    cand["flags"] = [(f + ",bright_contaminant").strip(",") if o else f for f, o in zip(f0, out)]
    return cand


def blend_pairs(rows):
    """rows: list of dicts with tic, ra, dec, period. Returns {tic: note} for stars that share a period
    (within 0.5%, or 2x) with another passed star less than one TESS pixel away."""
    import math
    notes = {}
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            sep = 3600 * math.hypot((a["ra"] - b["ra"]) * math.cos(math.radians(a["dec"])), a["dec"] - b["dec"])
            same = any(abs(a["period"] - b["period"] * k) / (b["period"] * k) < 0.005 for k in (1, 2, 0.5))
            if same and sep < BLEND_SEP_AS:
                for x, y in ((a, b), (b, a)):
                    notes[x["tic"]] = (f"BLEND PAIR: same period as TIC {y['tic']} only {sep:.0f}\" away "
                                       f"(under one TESS pixel) - one system; TESS can't tell which star varies")
    return notes
PIXEL_PERIOD_TOL = 0.05        # pixel-check period must match the candidate's within 5% (or 2x / 0.5x)
REPEAT_TOL = 0.001             # periods within 0.1% count as "the same"


def period_history(dirs, exclude):
    """(tic, period) for every candidate in every earlier field under `dirs`."""
    rows = []
    for d in dirs:
        d = Path(d)
        if not d.exists():
            continue
        for f in list(d.glob("candidates.csv")) + list(d.glob("*/candidates.csv")):
            if f.parent.resolve() == exclude.resolve():
                continue
            try:
                c = pd.read_csv(f, dtype={"tic": str}, usecols=["tic", "best_period_d"])
                rows.append(c.assign(field=f.parent.name))
            except Exception:
                pass
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["tic", "best_period_d", "field"])


def flag_repeats(cand, hist):
    """Add 'repeat_period' to stars whose period also turns up in unrelated stars in other fields
    more often than chance allows. Instrument artefacts (e.g. 7.417 d) repeat; real stars don't."""
    from math import exp, lgamma, log
    hist = hist.dropna(subset=["best_period_d"])
    if hist.empty:
        cand["repeat_matches"] = 0
        return cand
    n = len(hist)
    lam = n * 2 * REPEAT_TOL / log(30 / 0.05)      # expected chance matches (log-uniform periods)
    hp, ht = hist["best_period_d"].values, hist["tic"].values
    matches, notes = [], []
    for r in cand.itertuples():
        m = (abs(hp - r.best_period_d) / r.best_period_d < REPEAT_TOL) & (ht != r.tic)
        k = len(set(ht[m]))
        # P(>= k chance matches) for a Poisson(lam), summed in log space: k can reach the hundreds
        # for an instrument period once the survey history is large (factorial(k) overflows a float)
        pval = max(0.0, 1 - sum(exp(-lam + i * log(lam) - lgamma(i + 1)) for i in range(k))) if k else 1.0
        matches.append(k)
        notes.append(k >= 2 and pval < 1e-3)
    cand = cand.copy()
    cand["repeat_matches"] = matches
    flags = cand["flags"].fillna("")
    cand.loc[notes, "flags"] = flags[notes].apply(lambda f: (f + ",repeat_period").strip(","))
    return cand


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


def shortlist(cand, n, min_agree, eb_slots=3, faint_slots=3):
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
    # reserved places: eclipsing-binary-like and faint (stacked) signals rank below big smooth
    # pulsators, but they are where Gaia is weakest, so always pixel-check a few of each
    kind = keep.get("kind_hint", pd.Series("", index=keep.index)).fillna("")
    for k, slots in (("eclipse-like", eb_slots), ("faint (stacked)", faint_slots)):
        extra = keep[(kind == k) & ~keep.index.isin(picked.index)].head(
            max(0, slots - int((kind[picked.index] == k).sum())))
        picked = pd.concat([picked, extra])
    d.loc[keep.index.difference(picked.index), "shortlist_reason"] = f"below top {n} by priority"
    d.loc[picked.index, "shortlist_reason"] = "SHORTLISTED"
    return picked, d


def _same_period(p, p0):
    return any(abs(p - p0 * k) / (p0 * k) < PIXEL_PERIOD_TOL for k in (1, 2, 0.5))


def pixel_verdicts(summary_csv, tics, periods=None):
    """PASS needs at least one ON TARGET sector at the candidate's own period (or 2x / 0.5x),
    and no OFF TARGET sector at that period. ON TARGET at some other period doesn't count."""
    out = {}
    periods = periods or {}
    try:
        s = pd.read_csv(summary_csv, dtype={"tic": str})
    except Exception:
        s = pd.DataFrame(columns=["tic", "verdict", "sector", "period_d"])
    for t in tics:
        r = s[s["tic"] == str(t)]
        p0 = periods.get(str(t))
        match = r["period_d"].apply(lambda p: True if p0 is None else _same_period(p, p0))
        on = (r["verdict"].str.startswith("ON TARGET") & match).sum()
        off = (r["verdict"].str.startswith("OFF TARGET") & match).sum()
        off_any = r["verdict"].str.startswith("OFF TARGET").sum()
        # an OFF TARGET sector counts against the star even at a different period: if the light in its
        # aperture is dominated by something else in that sector, its light curve can't be trusted either
        if on and not off and on > off_any:
            v = "PASS"
        elif off:
            v = "FAIL"
        elif len(r):
            v = "FAIL (period not confirmed)"
        else:
            v = "NOT CHECKED"
        detail = "; ".join(f"s{int(x.sector)}: {x.verdict.split(':')[0]} (P {x.period_d:.4f} d"
                           + ("" if p0 is None or _same_period(x.period_d, p0) else ", wrong period")
                           + ")" for x in r.itertuples())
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
        tn = out / "tars_check.txt"
        if tn.exists():
            L.append(f"  TARS (Boyle+ 2026): {tn.read_text().strip()}")
        tl = out / "tess_lit_check.txt"
        if tl.exists():
            L.append(f"  TESS literature catalogues: {tl.read_text().strip()}")
        gd = out / "gaia_dr4_check.txt"
        if gd.exists():
            L.append(f"  Gaia DR4: {gd.read_text().strip()}")
    if char is not None and len(char):
        L += ["", "PASSED - characterized (vsx/vsx_submissions.csv):"]
        for _, r in char.iterrows():
            L.append(f"  TIC {r['TIC']}: type {r['Suggested type']}, P = {r['Period (d)']} d, "
                     f"{r['Max mag']}-{r['Min mag']} TESS mag, epoch BJD {r['Epoch of max (BJD)']}")
            L.append(f"      quality: {r.get('Quality', 'n/a')}")
            if str(r.get("Gaia DR4", "") or "") not in ("", "nan"):
                L.append(f"      {r['Gaia DR4']}")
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
    ap.add_argument("--max-parallax", type=float, default=None,
                    help="skip stars nearer than 1/parallax; 2.0 = beyond 500 pc, outside TARS")
    ap.add_argument("--skip-gaia-variables", action="store_true",
                    help="discovery mode: don't search stars Gaia DR4 already flags VARIABLE")
    ap.add_argument("--out", default="results")
    ap.add_argument("--shortlist", type=int, default=10, help="how many candidates to pixel-check")
    ap.add_argument("--min-agree", type=int, default=2, help="sectors that must agree on the period")
    ap.add_argument("--eb-slots", type=int, default=3,
                    help="extra pixel-check places for eclipse-like candidates outside the top --shortlist")
    ap.add_argument("--faint-slots", type=int, default=3,
                    help="extra pixel-check places for faint (stacked) candidates outside the top --shortlist")
    ap.add_argument("--stack-min", type=float, default=0,
                    help="faint-signal lane in the screen (stacked periodograms); 25 recommended, 0 = off")
    ap.add_argument("--discoverer", default="W. O. Harris III")
    ap.add_argument("--skip-screen", action="store_true", help="re-use an existing screen in --out")
    ap.add_argument("--history", action="append", default=[],
                    help="folder(s) with earlier fields' results, for the repeated-period filter "
                         "(night_run.py passes these; can be given several times)")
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
                           "--tmag-max", args.tmag_max, "--max-stars", args.max_stars, "--out", out]
                          + (["--max-parallax", args.max_parallax] if args.max_parallax else [])
                          + (["--stack-min", args.stack_min] if args.stack_min else [])
                          + (["--skip-gaia-variables"] if args.skip_gaia_variables else []))
        steps.append(("screen", ok, mins))
        if not ok:
            write_report(out, args, steps)
            # a failed screen (e.g. MAST "Request failed") must not count as a finished field:
            # a non-zero exit makes night_run record an error, so the field is retried later
            sys.exit(2)
    cand_csv = out / "candidates.csv"
    if not cand_csv.exists():
        print(f"No {cand_csv} - nothing to do.")
        write_report(out, args, steps)
        return

    # 2. shortlist
    cand = pd.read_csv(cand_csv, dtype={"tic": str})
    hist = period_history(args.history, out)
    cand = flag_repeats(cand, hist)
    cand = flag_bright_contaminants(cand)
    if not args.selftest:
        cand, lit_note = flag_tess_literature(cand, args.ra, args.dec, args.radius)
        print(f"TESS literature check: {lit_note}")
        (out / "tess_lit_check.txt").write_text(lit_note + "\n")
        gv = gaia_dr4_variables(args.ra, args.dec, args.radius)
        cand, g_note = flag_gaia_dr4(cand, args.ra, args.dec, args.radius,
                                     gv=gv if gv is not None else "failed")
        print(f"Gaia DR4 check: {g_note}")
        (out / "gaia_dr4_check.txt").write_text(g_note + "\n")
        known, kfail = known_variable_periods(args.ra, args.dec, args.radius, gv)
        cand, n_kn = flag_known_neighbours(cand, known)
        kn_note = (f"{len(known)} catalogued variables with periods in the field; {n_kn} candidate(s) share a period "
                   f"with one {KNOWN_NBR_MIN_AS:.0f}-{KNOWN_NBR_AS:.0f}\" away (dropped)")
        if kfail:
            kn_note += f"; QUERY FAILED for {', '.join(kfail)} (not checked)"
        for r in cand[cand["known_nbr"] != ""].itertuples():
            kn_note += f"\n  TIC {r.tic} (P {r.best_period_d:.5g} d): {r.known_nbr}"
        print(f"Known-neighbour check: {kn_note}")
        (out / "known_neighbour_check.txt").write_text(kn_note + "\n")
    n_bc = int(cand["flags"].fillna("").str.contains("bright_contaminant").sum())
    if n_bc:
        print(f"Bright-contaminant check: {n_bc} star(s) next to a neighbour >= {CONTAMINANT_DMAG:.0f} mag brighter (dropped)")
    n_rep = int(cand["flags"].fillna("").str.contains("repeat_period").sum())
    print(f"\nRepeated-period check against {len(hist)} candidates from "
          f"{hist['field'].nunique() if len(hist) else 0} earlier field(s): {n_rep} flagged")
    if tars.lookup() is None:
        print("\nWARNING: no TARS lookup file - run  tars.py --download  once. Candidates are NOT "
              "being checked against TARS.")
        tars_note = "NOT CHECKED (run tars.py --download)"
    else:
        tflags = [tars.check(r.tic, r.best_period_d) for r in cand.itertuples()]
        f0 = cand["flags"].fillna("")
        cand["flags"] = [(f + "," + t).strip(",") if t else f for f, t in zip(f0, tflags)]
        n_in = sum(t == "in_TARS" for t in tflags)
        n_other = sum(t == "TARS_other_period" for t in tflags)
        tars_note = f"{n_in} already in TARS at the same period (dropped), {n_other} in TARS at a different period (kept)"
        print(f"TARS check: {tars_note}")
    (out / "tars_check.txt").write_text(tars_note + "\n")
    picked, table = shortlist(cand, args.shortlist, args.min_agree, args.eb_slots, args.faint_slots)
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
        verdicts = pixel_verdicts(pc / "summary.csv", picked["tic"],
                                  dict(zip(picked["tic"], picked["best_period_d"])))
    passed = [t for t, (v, _) in verdicts.items() if v == "PASS"]
    print(f"\nPassed pixel check: {', '.join(passed) or 'none'}")
    retry = [t for t, (v, _) in verdicts.items() if v == "NOT CHECKED"]
    if retry:
        # no usable TESSCut cutouts (usually a failed download): not a rejection, try again later
        pr = picked[picked["tic"].isin(retry)][["tic", "best_period_d"]]
        pr.to_csv(out / "pixel_retry.csv", index=False)
        print(f"Pixel check NOT CHECKED (retry later): {', '.join(retry)}")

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
            if "gaia_dr4" in cand:
                gmap = dict(zip(cand["tic"].astype(str), cand["gaia_dr4"]))
                char["Gaia DR4"] = [gmap.get(t, "") for t in char["TIC"]]
                char.to_csv(f, index=False)
            rows = [dict(tic=str(r["TIC"]), ra=float(r["RA deg"]), dec=float(r["Dec deg"]), period=float(r["Period (d)"]))
                    for _, r in char.iterrows()]
            notes = blend_pairs(rows)
            if notes:
                q = char["Quality"].fillna("OK").astype(str)
                char["Quality"] = [((qq if qq != "OK" else "") + (" | " if qq != "OK" else "") + notes[t])
                                   if t in notes else qq for t, qq in zip(char["TIC"], q)]
                char.to_csv(f, index=False)
                print(f"Blend pairs: {', '.join(sorted(notes))}")

    # 5. report
    write_report(out, args, steps, cand, table, verdicts, char)


if __name__ == "__main__":
    main()
