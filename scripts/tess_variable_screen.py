#!/usr/bin/env python3
"""
tess_variable_screen.py  -  hunt for uncatalogued variable stars in public TESS data

What it does
  1. Finds every star brighter than --tmag-max in a patch of sky (TESS Input Catalog).
  2. Downloads their TESS full-frame-image light curves (QLP and TESS-SPOC) from NASA MAST.
  3. Screens each light curve with two period searches:
       - Lomb-Scargle  (smooth variation: pulsators, rotators, ellipsoidal binaries)
       - Box Least Squares (BLS) (eclipse-like dips: eclipsing binaries)
  4. Ranks the stars, flags common false alarms, and for the top candidates checks:
       - whether the star is already a known variable (VSX, Gaia DR3, ASAS-SN)
       - whether a bright neighbour could be the real source (Gaia DR3 neighbours)
  5. Writes a ranked CSV plus a diagnostic plot for each top candidate.

Setup (Fedora, one time)
  python3 -m venv ~/tess-env
  source ~/tess-env/bin/activate
  pip install lightkurve astroquery astropy numpy pandas matplotlib

Run
  source ~/tess-env/bin/activate
  python3 tess_variable_screen.py --selftest                  # quick offline check (no downloads)
  python3 tess_variable_screen.py --ra 120.0 --dec -50.0      # real run, 0.5 deg radius, Tmag <= 13

  Useful options:
    --radius 0.5        search radius in degrees (bigger = more stars, more downloads)
    --tmag-max 13       faintest TESS magnitude to include
    --sector 34         only use this TESS sector (default: every sector available)
    --max-stars 2000    safety cap on how many stars to process
    --top 50            how many candidates get catalogue checks and plots
    --out results       output folder (downloads are cached in <out>/cache and reused)

How candidates are chosen (version 2)
  - The whole field is checked against VSX, Gaia DR3 and ASAS-SN in one bulk query, so
    already-known variables are set aside before ranking instead of crowding the top.
  - Unknown stars are ranked by "priority": signal strength, boosted when the same period
    shows up in other sectors (x2 max) and when the amplitude is below ~50 ppt, which ground
    surveys usually miss (x1.5); systematic-looking flags cut it to 30 %.
  - Signals weaker than --min-score (default 10) are ignored; pure noise scores about 5.

Outputs (in --out)
  all_stars.csv        one row per light curve screened, with all metrics
  candidates.csv       top UNKNOWN candidates by priority, with neighbour checks and flags
  known_variables.csv  catalogued variables we detected, with the catalogue entry beside our
                       period: a good sanity check that the pipeline finds real things
  plots/TIC*.png       light curve, periodogram and folded light curves per candidate
  summary.txt          what was run and how many candidates look new

Reading the results
  status = POSSIBLY NEW  -> no catalogue match within 30"  -> look at the plot first
  status = KNOWN         -> already catalogued (good sanity check if the period agrees)
  flags:
    common_period  many stars in the field share this period: usually a systematic or one
                   bright variable leaking into its neighbours. Treat with suspicion.
    long_period    period longer than ~1/3 of the data span: hard to trust from one sector.
    orbit_alias    near TESS's 13.7-day orbit (or half): classic spacecraft systematic.
    bright_neighbor  a Gaia star within 63" (3 TESS pixels) that is not much fainter.
                   The variability may belong to the neighbour. Must be checked in pixels.
    multi_sector_disagree  different sectors give different periods.
    shared_period  exactly one other star shows the same period: one of the two is probably
                   the real variable leaking light into the other's aperture.
    bad_lc         broken or wildly noisy light curve; ranked last.

Nothing here is a discovery yet. Candidates still need pixel-level checks and confirmation
in a second data set (another sector, ZTF or ASAS-SN) before submitting to AAVSO VSX.
"""

import argparse
import math
import os
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

TESS_ORBIT_D = 13.7
VIZIER_VSX = "B/vsx/vsx"
VIZIER_GAIA_VARI = "I/358/vclassre"
VIZIER_ASASSN = "II/366/catalog"
VIZIER_GAIA_DR3 = "I/355/gaiadr3"
MATCH_RADIUS_AS = 30.0          # catalogue match radius, arcsec (~1.5 TESS pixels)
NEIGHBOR_RADIUS_AS = 63.0       # 3 TESS pixels
NEIGHBOR_DMAG = 2.5             # neighbours up to this much fainter can still cause it


class Heartbeat:
    """Spinning 'still working' indicator with elapsed time, shown while something slow runs.

        with Heartbeat("Querying TIC") as hb:
            ...            # hb.label = "new text" updates the message
    """
    FRAMES = "|/-\\"

    def __init__(self, label):
        self.label = label
        self._stop = threading.Event()
        self._t0 = time.time()

    def _spin(self):
        i = 0
        while not self._stop.wait(0.25):
            el = int(time.time() - self._t0)
            print(f"\r  {self.FRAMES[i % 4]} {self.label}  [{el // 60}:{el % 60:02d}]      ",
                  end="", flush=True)
            i += 1

    def __enter__(self):
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        el = int(time.time() - self._t0)
        mark = "done" if exc[0] is None else "stopped"
        print(f"\r  {mark}: {self.label}  [{el // 60}:{el % 60:02d}]      ", flush=True)
        return False


# --------------------------------------------------------------------------------------
# Light-curve screening (pure numpy/astropy, no network)
# --------------------------------------------------------------------------------------

def _robust_std(x):
    x = x[np.isfinite(x)]
    if x.size < 5:
        return np.nan
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def _segments(t, gap=0.5):
    """Split a light curve into continuous pieces at gaps longer than `gap` days."""
    breaks = np.where(np.diff(t) > gap)[0] + 1
    return np.split(np.arange(t.size), breaks)


def clean_lightcurve(t, f):
    """Normalise, remove gross outliers and slow per-segment trends.

    Detrending uses a 2nd-order polynomial per continuous segment, which removes slow
    spacecraft drifts but also suppresses real variations slower than a few days.
    """
    m = np.isfinite(t) & np.isfinite(f)
    t, f = np.asarray(t, float)[m], np.asarray(f, float)[m]
    if t.size < 100:
        return None, None
    order = np.argsort(t)
    t, f = t[order], f[order]
    med = np.nanmedian(f)
    if not np.isfinite(med) or med <= 0:
        return None, None
    f = f / med - 1.0

    out_t, out_f = [], []
    for idx in _segments(t):
        if idx.size < 30:
            continue
        ts, fs = t[idx], f[idx]
        if ts[-1] - ts[0] > 3.0:            # trim ramps at segment ends
            keep_edge = (ts > ts[0] + 0.5) & (ts < ts[-1] - 0.5)
            ts, fs = ts[keep_edge], fs[keep_edge]
            if ts.size < 30:
                continue
        x = ts - ts.mean()
        try:
            coef = np.polyfit(x, fs, 2)
            fs = fs - np.polyval(coef, x)
        except Exception:
            fs = fs - np.median(fs)
        out_t.append(ts)
        out_f.append(fs)
    if not out_t:
        return None, None
    t, f = np.concatenate(out_t), np.concatenate(out_f)

    # clip only strong upward outliers (cosmic rays / scattered light); keep dips
    s = _robust_std(f)
    keep = f < np.median(f) + 6 * s
    return t[keep], f[keep]


def _bin(t, f, width_d):
    if t.size == 0:
        return t, f
    edges = np.arange(t.min(), t.max() + width_d, width_d)
    which = np.digitize(t, edges)
    bt, bf = [], []
    for k in np.unique(which):
        sel = which == k
        if sel.sum() >= 2:
            bt.append(t[sel].mean())
            bf.append(f[sel].mean())
    return np.array(bt), np.array(bf)


def screen(t, f):
    """Return a dict of variability metrics for one light curve."""
    from astropy.timeseries import LombScargle, BoxLeastSquares

    t, f = clean_lightcurve(t, f)
    if t is None:
        return None

    n = t.size
    span = t.max() - t.min()
    dt = np.median(np.diff(t))
    # point-to-point noise: insensitive to real slow variability
    noise = _robust_std(np.diff(f)) / math.sqrt(2)
    rms = _robust_std(f)

    res = dict(n_points=n, span_d=span, cadence_min=dt * 1440, noise_ppt=noise * 1e3,
               rms_ppt=rms * 1e3)

    # ---- Lomb-Scargle
    pmin = max(4 * dt, 0.04)
    pmax = min(span / 2.0, 15.0)
    ls = LombScargle(t, f)
    freq, power = ls.autopower(minimum_frequency=1 / pmax, maximum_frequency=1 / pmin,
                               samples_per_peak=10)
    k = int(np.argmax(power))
    p_ls = 1 / freq[k]
    model = ls.model(np.linspace(0, p_ls, 200), freq[k])
    amp = 0.5 * (model.max() - model.min())
    sigma_amp = noise * math.sqrt(2.0 / n) if noise > 0 else np.nan
    res.update(ls_period_d=p_ls, ls_power=float(power[k]), ls_amp_ppt=amp * 1e3,
               ls_snr=amp / sigma_amp if sigma_amp else np.nan)
    res["_ls"] = (freq, power)

    # ---- BLS on 30-minute bins (fast, and matches eclipse durations)
    bt, bf = _bin(t, f, 30 / 1440)
    res.update(bls_period_d=np.nan, bls_depth_ppt=np.nan, bls_snr=np.nan,
               bls_duration_h=np.nan, bls_t0=np.nan)
    if bt.size > 50 and span > 1.0:
        try:
            bnoise = _robust_std(np.diff(bf)) / math.sqrt(2)
            bls = BoxLeastSquares(bt, bf, dy=np.full(bt.size, bnoise if bnoise > 0 else 1e-3))
            periods = np.exp(np.linspace(np.log(0.3), np.log(min(span / 2, 15)), 4000))
            durations = np.array([0.04, 0.08, 0.12, 0.2])
            durations = durations[durations < periods.min()]
            r = bls.power(periods, durations, objective="snr")
            j = int(np.argmax(r.power))
            res.update(bls_period_d=float(r.period[j]), bls_depth_ppt=float(r.depth[j]) * 1e3,
                       bls_snr=float(r.power[j]), bls_duration_h=float(r.duration[j]) * 24,
                       bls_t0=float(r.transit_time[j]))
        except Exception:
            pass

    res["score"] = np.nanmax([res["ls_snr"] * min(1.0, res["ls_power"] / 0.2), res["bls_snr"]])
    res["kind_hint"] = _kind_hint(res)
    res["_lc"] = (t, f)
    return res


def _kind_hint(r):
    bls, ls = r.get("bls_snr", np.nan), r.get("ls_snr", np.nan)
    if np.isfinite(bls) and bls > 10 and (r.get("ls_power", 0) < 0.3 or bls > (ls if np.isfinite(ls) else 0)):
        return "eclipse-like"
    if r.get("ls_power", 0) > 0.5:
        return "periodic/smooth"
    if r.get("ls_power", 0) > 0.2:
        return "quasi-periodic"
    return "weak"


# --------------------------------------------------------------------------------------
# Data access (MAST / VizieR)
# --------------------------------------------------------------------------------------

def find_stars(ra, dec, radius_deg, tmag_max, max_parallax=None):
    from astroquery.mast import Catalogs
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    c = SkyCoord(ra * u.deg, dec * u.deg)
    print(f"Querying TIC within {radius_deg} deg of RA {ra}, Dec {dec} ...", flush=True)
    with Heartbeat("waiting for the TESS Input Catalog"):
        tic = Catalogs.query_region(c, radius=radius_deg * u.deg, catalog="TIC")
    df = tic.to_pandas()
    df = df[(df["Tmag"] <= tmag_max) & (df["objType"] == "STAR")]
    n_all = len(df)
    if max_parallax is not None and "plx" in df:
        # TARS (Boyle+ 2026) already covers parallax > 2 mas; keep the stars it doesn't
        df = df[~(df["plx"] > max_parallax)]
        print(f"  {n_all - len(df)} stars with parallax > {max_parallax} mas skipped "
              f"(nearer than ~{1000 / max_parallax:.0f} pc; already covered by TARS)", flush=True)
    df = df[["ID", "ra", "dec", "Tmag", "GAIA", "Teff", "rad"]].copy()
    df["ID"] = df["ID"].astype(str)
    print(f"  {len(df)} stars with Tmag <= {tmag_max}", flush=True)
    return df



def drop_gaia_dr4_variables(stars, ra, dec, radius_deg, match_as=3.0):
    """Remove stars that Gaia DR4 (2 Dec 2026) already flags VARIABLE, so the search time goes on
    stars that could be new. Queries the ESA Gaia archive (DR4 is not in VizieR yet). If the
    query fails, warns and keeps every star."""
    import io
    import requests
    q = f"""SELECT g.ra, g.dec FROM gaiadr4.gaia_source AS g
WHERE g.phot_variable_flag = 'VARIABLE' AND g.phot_g_mean_mag < 16
  AND 1 = CONTAINS(POINT(g.ra, g.dec), CIRCLE({ra}, {dec}, {radius_deg + 0.02}))"""
    print("Querying Gaia DR4 for stars already flagged VARIABLE ...", flush=True)
    gv = None
    for attempt in range(3):                      # the archive returns 503s at busy times
        try:
            with Heartbeat("waiting for the Gaia archive"):
                r = requests.post("https://gea.esac.esa.int/tap-server/tap/sync",
                                  data=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q), timeout=180)
            r.raise_for_status()
            gv = pd.read_csv(io.StringIO(r.text))
            break
        except Exception as e:  # noqa: BLE001
            print(f"  Gaia DR4 query failed (attempt {attempt + 1}/3): {e}", flush=True)
            if attempt < 2:
                time.sleep(60 * (attempt + 1))
    if gv is None:
        print("  WARNING: Gaia DR4 unavailable; keeping all stars", flush=True)
        return stars
    if not len(gv):
        print("  no Gaia DR4 variables in this field", flush=True)
        return stars
    gr, gd = gv["ra"].values, gv["dec"].values
    cosd = np.cos(np.radians(dec))
    known = [bool(np.min(3600 * np.hypot((gr - a) * cosd, gd - b)) <= match_as)
             for a, b in zip(stars["ra"].values, stars["dec"].values)]
    out = stars[~np.array(known, dtype=bool)].copy()
    print(f"  {sum(known)} of {len(stars)} stars already flagged VARIABLE in Gaia DR4 skipped; "
          f"{len(out)} left to search", flush=True)
    return out


def find_lightcurves(ra, dec, radius_deg, sector=None):
    from astroquery.mast import Observations
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    c = SkyCoord(ra * u.deg, dec * u.deg)
    print("Querying MAST for QLP / TESS-SPOC light curves ...", flush=True)
    kw = dict(coordinates=c, radius=radius_deg * u.deg, obs_collection="HLSP",
              provenance_name=["QLP", "TESS-SPOC"], dataproduct_type="timeseries")
    if sector is not None:
        kw["sequence_number"] = int(sector)
    with Heartbeat("waiting for the MAST light-curve list"):
        obs = Observations.query_criteria(**kw).to_pandas()
    if obs.empty:
        return obs
    obs["tic"] = obs["target_name"].astype(str).str.replace("^0+", "", regex=True)
    print(f"  {len(obs)} light-curve observations, sectors: "
          f"{sorted(obs['sequence_number'].dropna().astype(int).unique().tolist())}", flush=True)
    return obs


def download(obs_rows, cache_dir):
    """Download light-curve FITS files for the given observation rows; returns paths."""
    from astroquery.mast import Observations
    from astropy.table import Table

    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    obsids = obs_rows["obsid"].astype(str).tolist()
    for i in range(0, len(obsids), 200):
        chunk = obsids[i:i + 200]
        with Heartbeat(f"getting file list {i + 1}-{i + len(chunk)} of {len(obsids)}"):
            prods = Observations.get_product_list(chunk)
        # QLP files end in _llc.fits, TESS-SPOC light curves in _lc.fits (skip pixel files)
        prods = prods[[str(fn).endswith("lc.fits") for fn in prods["productFilename"]]]
        if len(prods) == 0:
            continue
        manifest = Observations.download_products(prods, download_dir=str(cache_dir),
                                                  cache=True)
        for row in manifest:
            if row["Status"] in ("COMPLETE", "SKIPPED") or os.path.exists(row["Local Path"]):
                paths[str(row["Local Path"])] = True
        print(f"  downloaded {min(i + 200, len(obsids))}/{len(obsids)}", flush=True)
    return list(paths)


def read_fits_lc(path):
    """Read time and flux from a QLP or TESS-SPOC light-curve file."""
    from astropy.io import fits
    with fits.open(path, memmap=False) as h:
        hdr0 = h[0].header
        d = h[1].data
        cols = [c.upper() for c in d.columns.names]
        t = np.array(d["TIME"], float)
        for name in ("KSPSAP_FLUX", "PDCSAP_FLUX", "SAP_FLUX"):
            if name in cols:
                f = np.array(d[name], float)
                break
        else:
            return None
        q = np.array(d["QUALITY"], int) if "QUALITY" in cols else np.zeros_like(t, int)
        good = (q == 0) & np.isfinite(t) & np.isfinite(f)
        tic = str(hdr0.get("TICID", hdr0.get("OBJECT", ""))).replace("TIC", "").strip()
        sector = hdr0.get("SECTOR", np.nan)
        author = "QLP" if "qlp" in os.path.basename(path).lower() else "TESS-SPOC"
        return dict(tic=tic.lstrip("0"), sector=sector, author=author,
                    time=t[good], flux=f[good])


# VizieR is mirrored at several sites; if one fails (e.g. a 404 from the main CDS server)
# the next is tried, and the first one that works is used for the rest of the run.
VIZIER_SERVERS = ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu", "vizier.nao.ac.jp",
                  "vizier.iucaa.in", "vizier.u-strasbg.fr"]
_viz_state = {"good": None, "reported": set(), "fails": {}, "gave_up": False}
VIZ_MAX_FAILS = 2   # after this many failures a mirror is skipped for the rest of the run


def viz_query(catalog, coord, radius, columns=("**",), row_limit=50, timeout=30):
    """query_region with automatic fallback across VizieR mirrors, and, when every mirror
    fails, to the source archive for the catalogues that have one (VSX -> AAVSO's VSX API;
    Gaia DR3 tables -> the ESA Gaia archive).

    Returns an astroquery TableList (or a list of astropy Tables from a fallback), or None.
    """
    r = _viz_mirrors(catalog, coord, radius, columns, row_limit, timeout)
    if r is not None or catalog not in _FALLBACKS:
        return r
    return _fallback_query(catalog, coord, radius, row_limit, timeout)


def _viz_mirrors(catalog, coord, radius, columns, row_limit, timeout):
    from astroquery.vizier import Vizier
    servers = ([_viz_state["good"]] if _viz_state["good"] else []) + \
              [s for s in VIZIER_SERVERS if s != _viz_state["good"]]
    # Circuit breaker: when every mirror is down, each query would otherwise wait out
    # every mirror's timeout (minutes per star), and a field runs out of time.
    servers = [s for s in servers if _viz_state["fails"].get(s, 0) < VIZ_MAX_FAILS]
    if not servers:
        if not _viz_state["gave_up"]:
            _viz_state["gave_up"] = True
            print("\n  VizieR looks down on every mirror; skipping further VizieR queries "
                  "this run. VSX and Gaia DR3 come from their own archives instead; other "
                  "catalogues (ASAS-SN, TESS literature) are marked 'query failed'.", flush=True)
        return None
    for server in servers:
        try:
            v = Vizier(columns=list(columns), row_limit=row_limit, timeout=timeout,
                       vizier_server=server)
            r = v.query_region(coord, radius=radius, catalog=catalog)
            if _viz_state["good"] != server:
                print(f"\n  (using VizieR server {server})", flush=True)
            _viz_state["good"] = server
            _viz_state["fails"][server] = 0
            return r
        except Exception as e:
            _viz_state["fails"][server] = _viz_state["fails"].get(server, 0) + 1
            if server not in _viz_state["reported"]:
                _viz_state["reported"].add(server)
                print(f"\n  VizieR server {server} failed: {type(e).__name__}: {str(e)[:120]}",
                      flush=True)
            if _viz_state["good"] == server:
                _viz_state["good"] = None
    return None


# ---- fallbacks for when VizieR is down -------------------------------------------------
VSX_API = "https://vsx.aavso.org/index.php"
GAIA_ARCHIVE_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"


def _fb_vsx(ra, dec, rdeg, row_limit, timeout):
    import requests
    r = requests.get(VSX_API, params=dict(view="api.list", ra=f"{ra:.6f}", dec=f"{dec:.6f}",
                                          radius=f"{rdeg:.5f}", format="json"), timeout=timeout)
    r.raise_for_status()
    o = r.json().get("VSXObjects") or []
    if isinstance(o, dict):
        o = o.get("VSXObject", [])
    if isinstance(o, dict):
        o = [o]

    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return np.nan
    rows = [dict(Name=x.get("Name", ""), Type=x.get("VariabilityType", ""), Period=num(x.get("Period")),
                 _RAJ2000=num(x.get("RA2000")), _DEJ2000=num(x.get("Declination2000"))) for x in o]
    df = pd.DataFrame(rows, columns=["Name", "Type", "Period", "_RAJ2000", "_DEJ2000"])
    return df.dropna(subset=["_RAJ2000", "_DEJ2000"])


def _gaia_tap(adql, timeout):
    import io
    import requests
    last = None
    for attempt in range(3):                     # the archive returns 503s when busy
        try:
            r = requests.post(GAIA_ARCHIVE_TAP, timeout=timeout,
                              data=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=adql))
            r.raise_for_status()
            return pd.read_csv(io.StringIO(r.text), dtype={"Source": str})
        except Exception as e:  # noqa: BLE001
            last = e
            if attempt < 2:
                time.sleep(15 * (attempt + 1))
    raise last


def _cone(ra, dec, rdeg, a="g"):
    return f"1 = CONTAINS(POINT({a}.ra, {a}.dec), CIRCLE({ra:.6f}, {dec:.6f}, {rdeg:.6f}))"


def _top(row_limit):
    return f"TOP {int(row_limit)} " if row_limit and row_limit > 0 else ""


def _fb_gaia_class(ra, dec, rdeg, row_limit, timeout):
    return _gaia_tap(f"""SELECT {_top(row_limit)}c.source_id AS "Source", c.best_class_name AS "Class",
  c.best_class_score AS "ClassSc", g.ra AS "_RAJ2000", g.dec AS "_DEJ2000"
FROM gaiadr3.vari_classifier_result AS c JOIN gaiadr3.gaia_source AS g ON g.source_id = c.source_id
WHERE {_cone(ra, dec, rdeg)}""", timeout)


def _fb_gaia_eb(ra, dec, rdeg, row_limit, timeout):
    return _gaia_tap(f"""SELECT {_top(row_limit)}e.source_id AS "Source", e.frequency AS "Freq",
  g.ra AS "_RAJ2000", g.dec AS "_DEJ2000"
FROM gaiadr3.vari_eclipsing_binary AS e JOIN gaiadr3.gaia_source AS g ON g.source_id = e.source_id
WHERE {_cone(ra, dec, rdeg)}""", timeout)


def _fb_gaia_source(ra, dec, rdeg, row_limit, timeout):
    return _gaia_tap(f"""SELECT {_top(row_limit)}g.source_id AS "Source", g.ra AS "RA_ICRS", g.dec AS "DE_ICRS",
  g.phot_g_mean_mag AS "Gmag", g.ra AS "_RAJ2000", g.dec AS "_DEJ2000"
FROM gaiadr3.gaia_source AS g WHERE {_cone(ra, dec, rdeg)}""", timeout)


_FALLBACKS = {"B/vsx/vsx": ("VSX API (vsx.aavso.org)", _fb_vsx),
              "I/358/vclassre": ("ESA Gaia archive", _fb_gaia_class),
              "I/358/veb": ("ESA Gaia archive", _fb_gaia_eb),
              "I/355/gaiadr3": ("ESA Gaia archive", _fb_gaia_source)}
_fb_state = {"fails": {}, "reported": set()}


def _fallback_query(catalog, coord, radius, row_limit, timeout):
    from astropy.table import Table
    name, fn = _FALLBACKS[catalog]
    if _fb_state["fails"].get(catalog, 0) >= VIZ_MAX_FAILS:
        return None
    try:
        df = fn(coord.ra.deg, coord.dec.deg, radius.to("deg").value, row_limit, max(timeout, 60))
    except Exception as e:  # noqa: BLE001
        _fb_state["fails"][catalog] = _fb_state["fails"].get(catalog, 0) + 1
        print(f"\n  fallback for {catalog} ({name}) failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
        return None
    _fb_state["fails"][catalog] = 0
    if catalog not in _fb_state["reported"]:
        _fb_state["reported"].add(catalog)
        print(f"\n  (VizieR down: {catalog} taken from the {name})", flush=True)
    return [Table.from_pandas(df)] if len(df) else []


def vizier_cone(catalog, ra, dec, radius_as, columns=("**",), row_limit=50):
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    r = viz_query(catalog, SkyCoord(ra * u.deg, dec * u.deg), radius_as * u.arcsec,
                  columns=columns, row_limit=row_limit, timeout=30)
    if r is None:
        return None  # query failed on every mirror
    return r[0].to_pandas() if len(r) else pd.DataFrame()


def check_catalogues(ra, dec):
    out = {}
    vsx = vizier_cone(VIZIER_VSX, ra, dec, MATCH_RADIUS_AS)
    if vsx is None:
        out["vsx"] = "query failed"
    elif vsx.empty:
        out["vsx"] = ""
    else:
        r = vsx.iloc[0]
        out["vsx"] = f"{r.get('Name', '?')} ({r.get('Type', '?')}, P={r.get('Period', '?')})"

    gv = vizier_cone(VIZIER_GAIA_VARI, ra, dec, MATCH_RADIUS_AS)
    if gv is None:
        out["gaia_vari"] = "query failed"
    else:
        out["gaia_vari"] = "" if gv.empty else str(gv.iloc[0].get("Class", "variable"))

    asn = vizier_cone(VIZIER_ASASSN, ra, dec, MATCH_RADIUS_AS)
    if asn is None:
        out["asassn"] = "query failed"
    elif asn.empty:
        out["asassn"] = ""
    else:
        r = asn.iloc[0]
        out["asassn"] = f"{r.get('ID', r.get('Name', '?'))} ({r.get('Type', '?')})"

    nb = vizier_cone(VIZIER_GAIA_DR3, ra, dec, NEIGHBOR_RADIUS_AS,
                     columns=("Source", "RA_ICRS", "DE_ICRS", "Gmag"), row_limit=200)
    out["brightest_neighbor"] = ""
    out["bright_neighbor"] = False
    if nb is not None and not nb.empty and "Gmag" in nb:
        nb = nb.dropna(subset=["Gmag"])
        sep = 3600 * np.hypot((nb["RA_ICRS"] - ra) * np.cos(np.radians(dec)), nb["DE_ICRS"] - dec)
        nb = nb.assign(sep=sep).sort_values("sep")
        if len(nb):
            target_g = nb.iloc[0]["Gmag"]          # nearest Gaia source = the target
            others = nb.iloc[1:]
            close = others[others["Gmag"] <= target_g + NEIGHBOR_DMAG]
            if len(close):
                b = close.sort_values("Gmag").iloc[0]
                out["brightest_neighbor"] = f"G={b['Gmag']:.1f} at {b['sep']:.0f}\" (target G={target_g:.1f})"
                out["bright_neighbor"] = True
    return out


def fetch_known(ra, dec, radius_deg):
    """One bulk cone query per catalogue for the whole field.

    Returns a DataFrame (ra, dec, cat, label) of every catalogued variable, or None if any
    query failed (the pipeline then falls back to per-candidate checks).
    """
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    c = SkyCoord(ra * u.deg, dec * u.deg)
    rows = []
    specs = [("vsx", VIZIER_VSX, ("Name", "Type", "Period")),
             ("gaia_vari", VIZIER_GAIA_VARI, ("Source", "Class", "ClassSc")),
             ("asassn", VIZIER_ASASSN, ("ID", "Name", "Type", "Per", "Period"))]
    print("Fetching all catalogued variables in the field (VSX, Gaia DR3, ASAS-SN) ...", flush=True)
    for key, cat, want in specs:
        with Heartbeat(f"downloading {key} variables for the field"):
            res = viz_query(cat, c, radius_deg * u.deg, columns=("**", "_RAJ2000", "_DEJ2000"),
                            row_limit=-1, timeout=120)
        if res is None:
            print(f"  {key}: query failed", flush=True)
            return None
        t = res[0].to_pandas() if len(res) else pd.DataFrame()
        print(f"  {key}: {len(t)} catalogued variables", flush=True)
        for _, r in t.iterrows():
            parts = [str(r[w]) for w in want if w in t.columns and pd.notna(r[w]) and str(r[w]).strip()]
            rows.append(dict(ra=r["_RAJ2000"], dec=r["_DEJ2000"], cat=key,
                             label=" ".join(parts) if parts else key))
    return pd.DataFrame(rows, columns=["ra", "dec", "cat", "label"])


def crossmatch_known(per_star, known):
    """Mark each star with catalogue labels of any known variable within MATCH_RADIUS_AS."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    per_star = per_star.copy()
    ok = per_star["ra"].notna()
    if known.empty or not ok.any():
        return per_star
    stars_c = SkyCoord(per_star.loc[ok, "ra"].values * u.deg, per_star.loc[ok, "dec"].values * u.deg)
    for cat in ("vsx", "gaia_vari", "asassn"):
        k = known[known["cat"] == cat]
        if k.empty:
            continue
        kc = SkyCoord(k["ra"].values * u.deg, k["dec"].values * u.deg)
        idx, sep, _ = stars_c.match_to_catalog_sky(kc)
        hit = sep.arcsec <= MATCH_RADIUS_AS
        labels = np.where(hit, k["label"].values[idx], "")
        per_star.loc[ok, cat] = labels
    return per_star


def neighbor_check(ra, dec):
    """Gaia DR3 neighbours within 3 TESS pixels that are bright enough to mimic the signal."""
    out = {"brightest_neighbor": "", "bright_neighbor": False}
    nb = vizier_cone(VIZIER_GAIA_DR3, ra, dec, NEIGHBOR_RADIUS_AS,
                     columns=("Source", "RA_ICRS", "DE_ICRS", "Gmag"), row_limit=200)
    if nb is None:
        out["brightest_neighbor"] = "query failed"
        return out
    if nb.empty or "Gmag" not in nb:
        return out
    nb = nb.dropna(subset=["Gmag"])
    sep = 3600 * np.hypot((nb["RA_ICRS"] - ra) * np.cos(np.radians(dec)), nb["DE_ICRS"] - dec)
    nb = nb.assign(sep=sep).sort_values("sep")
    if len(nb) < 2:
        return out
    target_g = nb.iloc[0]["Gmag"]
    close = nb.iloc[1:][nb.iloc[1:]["Gmag"] <= target_g + NEIGHBOR_DMAG]
    if len(close):
        b = close.sort_values("Gmag").iloc[0]
        out["brightest_neighbor"] = f"G={b['Gmag']:.1f} at {b['sep']:.0f}\" (target G={target_g:.1f})"
        out["bright_neighbor"] = True
    return out


def priority_score(row):
    """Ranking for unknown stars: favour signals that are real AND likely missed before.

    - multi-sector agreement: the same period in other sectors -> up to x2
    - low amplitude (< 50 ppt): below what ground surveys like ASAS-SN usually catch -> x1.5
    - systematic-looking flags -> x0.3
    """
    s = row.get("score", 0.0)
    if not np.isfinite(s):
        return 0.0
    mult = 1.0
    n = row.get("n_sectors", 1) or 1
    if n > 1:
        mult *= 1 + min(1.0, row.get("sectors_agree", 0) / (n - 1))
    amp = np.nanmax([row.get("ls_amp_ppt", np.nan), row.get("bls_depth_ppt", np.nan)])
    if np.isfinite(amp) and amp < 50:
        mult *= 1.5
    flags = str(row.get("flags", ""))
    if "bad_lc" in flags:
        return 0.0
    if any(f in flags for f in ("common_period", "orbit_alias", "multi_sector_disagree")):
        mult *= 0.3
    if "long_period" in flags:
        mult *= 0.3
    return s * mult


# --------------------------------------------------------------------------------------
# Ranking, flags, plots
# --------------------------------------------------------------------------------------

def add_flags(df):
    df = df.copy()
    flags = [[] for _ in range(len(df))]

    # periods shared by many stars in the field -> systematics or one leaking variable
    best_p = np.where(df["bls_snr"] > df["ls_snr"].fillna(0), df["bls_period_d"], df["ls_period_d"])
    df["best_period_d"] = best_p
    strong = df["score"] > np.nanpercentile(df["score"], 75) if len(df) > 8 else df["score"] > 0
    logp = np.log(df["best_period_d"].astype(float))
    for i in range(len(df)):
        p = df["best_period_d"].iloc[i]
        if not np.isfinite(p):
            continue
        same = np.abs(logp - np.log(p)) < 0.005           # within 0.5 %
        n_same = int((same & strong).sum())
        if n_same >= max(3, 0.02 * len(df)):
            flags[i].append("common_period")
        elif n_same == 2 and strong.iloc[i]:
            flags[i].append("shared_period")    # another star has it too: one may contaminate the other
        if df["ls_amp_ppt"].iloc[i] > 1000 or df["rms_ppt"].iloc[i] > 2000:
            flags[i].append("bad_lc")
        if p > df["span_d"].iloc[i] / 3:
            flags[i].append("long_period")
        for alias in (TESS_ORBIT_D, TESS_ORBIT_D / 2):
            if abs(p - alias) / alias < 0.05:
                flags[i].append("orbit_alias")
    df["flags"] = [",".join(sorted(set(f))) for f in flags]
    return df


def combine_sectors(df):
    """One row per star: keep its best-scoring sector, note period agreement across sectors."""
    rows = []
    for tic, g in df.groupby("tic"):
        g = g.sort_values("score", ascending=False)
        best = g.iloc[0].copy()
        best["n_sectors"] = len(g)
        best["sectors"] = ",".join(str(int(s)) for s in sorted(g["sector"].dropna().unique()))
        if len(g) > 1:
            p = best["best_period_d"]
            others = g["best_period_d"].iloc[1:]
            good = g["score"].iloc[1:] > 0.5 * best["score"]
            agree = [abs(o - p) / p < 0.02 or abs(o - 2 * p) / p < 0.04 or abs(2 * o - p) / p < 0.04
                     for o in others[good]]
            if good.any() and not any(agree):
                best["flags"] = ",".join(x for x in [best["flags"], "multi_sector_disagree"] if x)
            best["sectors_agree"] = sum(agree)
        else:
            best["sectors_agree"] = 0
        rows.append(best)
    return pd.DataFrame(rows)


def plot_candidate(row, lc, ls, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, f = lc
    freq, power = ls
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    title = (f"TIC {row['tic']}  Tmag {row.get('Tmag', np.nan):.1f}  sector {row['sector']} "
             f"({row['author']})  status: {row.get('status', '')}  {row.get('flags', '')}")
    fig.suptitle(title, fontsize=10)

    ax[0, 0].plot(t, f * 1e3, ",k", alpha=0.6)
    bt, bf = _bin(t, f, 30 / 1440)
    ax[0, 0].plot(bt, bf * 1e3, ".", ms=2, color="tab:red")
    ax[0, 0].set(xlabel="Time (BTJD)", ylabel="Relative flux (ppt)", title="Light curve (detrended)")

    ax[0, 1].plot(1 / freq, power, "k-", lw=0.6)
    ax[0, 1].set(xscale="log", xlabel="Period (d)", ylabel="LS power",
                 title=f"Lomb-Scargle: P={row['ls_period_d']:.4f} d")
    ax[0, 1].axvline(row["ls_period_d"], color="tab:red", alpha=0.4)

    def fold(axh, p, label):
        if not np.isfinite(p):
            axh.set_visible(False)
            return
        ph = ((t - t.min()) / p) % 1.0
        axh.plot(ph, f * 1e3, ",k", alpha=0.4)
        axh.plot(ph + 1, f * 1e3, ",k", alpha=0.4)
        bph, bfl = _bin(np.sort(ph), f[np.argsort(ph)], 0.01)
        axh.plot(bph, bfl * 1e3, "-", color="tab:red")
        axh.set(xlabel="Phase", ylabel="ppt", title=label)

    fold(ax[1, 0], row["ls_period_d"], f"Folded at LS period {row['ls_period_d']:.4f} d")
    pb = row["bls_period_d"]
    fold(ax[1, 1], 2 * pb if np.isfinite(pb) else pb,
         f"Folded at 2 x BLS period {2 * pb:.4f} d (eclipsing binaries show two dips)"
         if np.isfinite(pb) else "")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------------------

def run(lcs, stars, args, out):
    """lcs: list of dicts from read_fits_lc (or synthetic). stars: TIC dataframe."""
    results, cache = [], {}
    with Heartbeat(f"screening 0/{len(lcs)} light curves") as hb:
      for i, lc in enumerate(lcs):
          hb.label = f"screening {i + 1}/{len(lcs)} light curves"
          r = screen(lc["time"], lc["flux"])
          if r is None:
              continue
          key = (lc["tic"], lc["sector"], lc["author"])
          cache[key] = (r.pop("_lc"), r.pop("_ls"))
          r.update(tic=lc["tic"], sector=lc["sector"], author=lc["author"])
          results.append(r)
    if not results:
        print("No usable light curves.")
        return None

    df = pd.DataFrame(results)
    # prefer QLP vs SPOC duplicates: keep the better-scoring one per tic+sector
    df = df.sort_values("score", ascending=False).drop_duplicates(["tic", "sector"])
    df = df.merge(stars, left_on="tic", right_on="ID", how="left")
    df = add_flags(df)
    df.drop(columns=["ID"], errors="ignore").to_csv(out / "all_stars.csv", index=False)

    per_star = combine_sectors(df)
    if getattr(args, "stack_min", 0):
        per_star = add_stacked(per_star, cache, args.min_score, args.stack_min)
    per_star["priority"] = per_star.apply(priority_score, axis=1)

    # ---- 1. check the WHOLE field against the catalogues in one go
    bulk_ok = False
    for col in ("vsx", "gaia_vari", "asassn"):
        per_star[col] = ""
    fake = getattr(args, "_fake_known", None)
    if fake is not None:          # self-test only: simulate catalogue matches offline
        known = pd.DataFrame(dict(ra=fake["ra"], dec=fake["dec"], cat="vsx", label="SELFTEST known"))
        bulk_ok = True
        per_star = crossmatch_known(per_star, known)
    elif not args.offline:
        known = fetch_known(args.ra, args.dec, args.radius + 0.02)
        if known is not None:
            bulk_ok = True
            per_star = crossmatch_known(per_star, known)
    is_known = (per_star[["vsx", "gaia_vari", "asassn"]] != "").any(axis=1)
    per_star["status"] = np.where(is_known, "KNOWN",
                                  "POSSIBLY NEW" if bulk_ok else "not checked")

    # sanity-check file: known variables we detected, with catalogue period alongside ours
    kv = per_star[is_known & (per_star["score"] >= args.min_score)]
    kv.sort_values("score", ascending=False)[
        [c for c in ("tic", "Tmag", "best_period_d", "kind_hint", "score", "vsx", "gaia_vari",
                     "asassn", "ra", "dec") if c in kv.columns]
    ].to_csv(out / "known_variables.csv", index=False)

    # ---- 2. rank the unknown stars only (known ones no longer crowd out new ones)
    pool = per_star[~is_known & (per_star["score"] >= args.min_score)]
    pool = pool.sort_values("priority", ascending=False)
    top = pool.head(args.top).copy()

    print(f"{int(is_known.sum())} stars matched known variables; "
          f"{len(pool)} unknown stars above score {args.min_score}. "
          f"Checking neighbours for the top {len(top)} ...", flush=True)
    (out / "plots").mkdir(exist_ok=True)
    extra = []
    for n_done, (_, row) in enumerate(top.iterrows(), 1):
        info = {}
        if not args.offline and np.isfinite(row.get("ra", np.nan)):
            if bulk_ok:
                with Heartbeat(f"[{n_done}/{len(top)}] TIC {row['tic']}: checking neighbours"):
                    info = neighbor_check(row["ra"], row["dec"])
            else:  # bulk query failed: fall back to per-star catalogue checks
                with Heartbeat(f"[{n_done}/{len(top)}] TIC {row['tic']}: checking catalogues"):
                    info = check_catalogues(row["ra"], row["dec"])
                known1 = any(info.get(k) and info.get(k) != "query failed"
                             for k in ("vsx", "gaia_vari", "asassn"))
                failed = any(info.get(k) == "query failed" for k in ("vsx", "gaia_vari", "asassn"))
                info["status"] = "KNOWN" if known1 else "CHECK (query failed)" if failed else "POSSIBLY NEW"
        info.setdefault("status", row["status"])
        for k in ("vsx", "gaia_vari", "asassn"):
            info.setdefault(k, row.get(k, ""))
        flags = row["flags"]
        if info.get("bright_neighbor"):
            flags = ",".join(x for x in [flags, "bright_neighbor"] if x)
        info["flags"] = flags
        extra.append(info)
        row = row.copy()
        row.update(info)
        key = (row["tic"], row["sector"], row["author"])
        if key in cache:
            plot_candidate(row, *cache[key], out / "plots" / f"TIC{row['tic']}.png")

    for col in ("status", "vsx", "gaia_vari", "asassn", "brightest_neighbor", "flags"):
        top[col] = [e.get(col, "") for e in extra]
    cols = ["tic", "status", "flags", "priority", "Tmag", "ra", "dec", "kind_hint", "best_period_d", "stack_z",
            "ls_period_d", "ls_amp_ppt", "ls_power", "ls_snr", "bls_period_d", "bls_depth_ppt",
            "bls_duration_h", "bls_snr", "score", "noise_ppt", "sector", "author", "n_sectors",
            "sectors", "sectors_agree", "vsx", "gaia_vari", "asassn", "brightest_neighbor",
            "Teff", "rad", "GAIA"]
    top = top[[c for c in cols if c in top.columns]]
    # clean "possibly new, no flags" candidates to the top, then by score
    top["_clean"] = (top["status"] == "POSSIBLY NEW") & (top["flags"] == "")
    top = top.sort_values(["_clean", "priority"], ascending=[False, False]).drop(columns="_clean")
    top.to_csv(out / "candidates.csv", index=False)

    n_new = (top["status"] == "POSSIBLY NEW").sum()
    n_clean = ((top["status"] == "POSSIBLY NEW") & (top["flags"] == "")).sum()
    summary = [
        f"Field: RA {args.ra}  Dec {args.dec}  radius {args.radius} deg  Tmag <= {args.tmag_max}",
        f"Light curves screened: {len(df)}  stars: {per_star.shape[0]}",
        f"Stars matching known variables: {int(is_known.sum())}  (see known_variables.csv)",
        f"Unknown stars with a signal (score >= {args.min_score}): {len(pool)}",
        f"Candidates written (top {len(top)} unknown by priority):",
        f"  possibly new:           {n_new}",
        f"  possibly new, no flags: {n_clean}   <- start with these",
        "",
        "Next steps for each 'possibly new' star: open its plot, check the pixel data for",
        "contamination, and confirm the period in another sector or in ZTF/ASAS-SN.",
    ]
    (out / "summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    print(f"\nResults in: {out.resolve()}")
    return top



# --------------------------------------------------------------------------------------
# Faint-signal lane: stack the periodograms of all sectors
# --------------------------------------------------------------------------------------
STACK_FREQ = np.arange(1 / 15.0, 25.0, 1 / (27.0 * 5))     # 0.04-15 d, ~5 samples per sector peak


def stacked_periodogram(lcs_tf):
    """Average the normalised Lomb-Scargle power of several sectors on one frequency grid.
    A signal present in every sector adds up; noise peaks, different in each sector, average out.
    Returns (best period, z-score of the peak, number of sectors where the peak shows on its own)."""
    from astropy.timeseries import LombScargle
    pw = []
    for t, f in lcs_tf:
        p = LombScargle(t, f).power(STACK_FREQ, method="fast")
        pw.append(p / np.median(p))                     # each sector in units of its own noise level
    pw = np.array(pw)
    m = pw.mean(axis=0)
    # ignore the lowest frequencies, where slow trends and the TESS orbit live
    ok = STACK_FREQ > 1 / 10.0
    k = int(np.argmax(np.where(ok, m, 0)))
    med = np.median(m[ok])
    mad = 1.4826 * np.median(np.abs(m[ok] - med)) or 1e-9
    z = (m[k] - med) / mad
    n_show = int((pw[:, k] > 5).sum())                  # >5x the sector's median power at that frequency
    return 1 / STACK_FREQ[k], float(z), n_show


def add_stacked(per_star, cache, min_score, stack_min, min_sectors=3):
    """For stars too faint to pass --min-score in any single sector, search the stacked
    periodogram. Detections get kind_hint 'faint (stacked)', flag 'stacked', and their score
    replaced by the stack z-score, so they can enter the candidate pool."""
    per_star = per_star.copy()
    per_star["stack_z"] = np.nan
    by_tic = {}
    for (tic, sec, auth), (lc, _) in cache.items():
        by_tic.setdefault(tic, {})[sec] = lc           # one light curve per sector
    todo = per_star[(per_star["score"] < min_score) & (per_star["n_sectors"] >= min_sectors)].index
    n_found = 0
    with Heartbeat(f"stacking sectors for {len(todo)} faint stars") as hb:
        for n_done, i in enumerate(todo, 1):
            hb.label = f"stacking sectors {n_done}/{len(todo)}"
            secs = by_tic.get(per_star.at[i, "tic"], {})
            if len(secs) < min_sectors:
                continue
            p, z, n_show = stacked_periodogram(list(secs.values()))
            per_star.at[i, "stack_z"] = z
            if z >= stack_min and n_show >= max(2, math.ceil(len(secs) / 2)):   # shows in half the sectors
                per_star.at[i, "best_period_d"] = p
                per_star.at[i, "ls_period_d"] = p
                per_star.at[i, "score"] = z
                per_star.at[i, "sectors_agree"] = n_show - 1      # sectors beyond the first that show it
                per_star.at[i, "kind_hint"] = "faint (stacked)"
                per_star.at[i, "flags"] = ",".join(x for x in [str(per_star.at[i, "flags"] or ""), "stacked"] if x)
                n_found += 1
    # a period that many stacked stars share is a systematic, not a star
    st = per_star["kind_hint"] == "faint (stacked)"
    if st.sum() >= 3:
        lp = np.log(per_star.loc[st, "best_period_d"].astype(float))
        for i in per_star[st].index:
            if (np.abs(lp - np.log(per_star.at[i, "best_period_d"])) < 0.005).sum() >= 3:
                per_star.at[i, "flags"] += ",common_period"
    print(f"  stacked search: {len(todo)} faint stars with {min_sectors}+ sectors, "
          f"{n_found} with a signal (z >= {stack_min})", flush=True)
    return per_star


def synthetic_field(n=60, seed=1, sectors=(98, 99)):
    """Fake stars for --selftest: noise-only stars plus injected variables, two sectors each."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, 27, 200 / 86400)          # one 27-day sector at QLP 200-s cadence
    t = t[(t < 13) | (t > 14)]                 # mid-sector downlink gap
    lcs, stars, truth = [], [], {}
    for i in range(n):
        tic = str(100000000 + i)
        noise = rng.uniform(0.3e-3, 2e-3)
        f = 1 + rng.normal(0, noise, t.size) + 2e-4 * np.sin(t / 9)
        kind = "none"
        if i % 10 == 0:                          # pulsator
            p = rng.uniform(0.1, 3)
            f += rng.uniform(1, 5) * noise * np.sin(2 * np.pi * t / p)
            kind = f"sine P={p:.3f}"
        elif i % 10 == 5:                        # eclipsing binary
            p = rng.uniform(0.8, 6)
            ph = (t / p) % 1
            d1, d2 = rng.uniform(3, 10) * noise, rng.uniform(1, 4) * noise
            f -= d1 * (np.abs(ph) < 0.02) + d1 * (np.abs(ph - 1) < 0.02) + d2 * (np.abs(ph - 0.5) < 0.02)
            kind = f"EB P={p:.3f}"
        for k, sec in enumerate(sectors):
            f2 = f if k == 0 else f + rng.normal(0, noise, t.size)   # fresh noise, same signal
            lcs.append(dict(tic=tic, sector=sec, author="QLP", time=t + 2000 + 30 * k, flux=f2 * 5000))
        stars.append(dict(ID=tic, ra=120 + i * 0.03, dec=-50.0, Tmag=rng.uniform(8, 13),
                          GAIA="", Teff=np.nan, rad=np.nan))
        truth[tic] = kind
    return lcs, pd.DataFrame(stars), truth


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ra", type=float, help="field centre RA (deg)")
    ap.add_argument("--dec", type=float, help="field centre Dec (deg)")
    ap.add_argument("--radius", type=float, default=0.5, help="search radius (deg)")
    ap.add_argument("--tmag-max", type=float, default=13.0)
    ap.add_argument("--sector", type=int, default=None)
    ap.add_argument("--max-stars", type=int, default=2000)
    ap.add_argument("--max-parallax", type=float, default=None,
                    help="skip stars with parallax above this (mas); 2.0 skips the TARS volume (< 500 pc)")
    ap.add_argument("--skip-gaia-variables", action="store_true",
                    help="drop stars Gaia DR4 already flags VARIABLE before downloading (discovery mode)")
    ap.add_argument("--top", type=int, default=50, help="unknown candidates to vet and plot")
    ap.add_argument("--stack-min", type=float, default=0,
                    help="faint-signal lane: also search stars below --min-score by stacking all their "
                         "sectors' periodograms; keep those with a stacked z-score >= this (0 = off; 25 recommended: "
                         "simulated noise with per-sector systematics reaches ~18)")
    ap.add_argument("--min-score", type=float, default=10.0,
                    help="ignore signals weaker than this (noise-only stars score ~5)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--offline", action="store_true", help="skip catalogue checks")
    ap.add_argument("--selftest", action="store_true", help="run on synthetic stars, no network")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.selftest:
        args.ra, args.dec, args.offline = 120.0, -50.0, True
        args.top = min(args.top, 15)
        lcs, stars, truth = synthetic_field()
        args._fake_known = stars[stars["ID"].isin(["100000000", "100000005"])]
        top = run(lcs, stars, args, out)
        fake_known = set(args._fake_known["ID"])
        injected = {k for k, v in truth.items() if v != "none"} - fake_known
        found = set(top["tic"]) & injected
        kv = pd.read_csv(out / "known_variables.csv", dtype={"tic": str})
        print(f"\nSelf-test: {len(found)}/{len(injected)} unknown injected variables are in the "
              f"candidate list ({len(top)} rows; pure-noise stars should not appear).")
        print(f"           {len(set(kv['tic']) & fake_known)}/{len(fake_known)} 'catalogued' variables "
              f"were moved to known_variables.csv.")
        for _, r in top.iterrows():
            print(f"  TIC {r['tic']}: truth={truth[r['tic']]:<14} found P={r['best_period_d']:.3f} "
                  f"({r['kind_hint']}) sectors agree {int(r['sectors_agree'])}/{int(r['n_sectors']) - 1} "
                  f"priority={r['priority']:.0f}")
        return

    if args.ra is None or args.dec is None:
        ap.error("--ra and --dec are required (or use --selftest)")

    stars = find_stars(args.ra, args.dec, args.radius, args.tmag_max, args.max_parallax)
    if args.skip_gaia_variables:
        stars = drop_gaia_dr4_variables(stars, args.ra, args.dec, args.radius)
    obs = find_lightcurves(args.ra, args.dec, args.radius, args.sector)
    if obs.empty:
        sys.exit("No QLP / TESS-SPOC light curves found here. Try another field or sector.")
    obs = obs[obs["tic"].isin(stars["ID"])]
    keep = stars.sort_values("Tmag")["ID"].head(args.max_stars)
    obs = obs[obs["tic"].isin(keep)]
    print(f"{obs['tic'].nunique()} stars with light curves ({len(obs)} files) to download", flush=True)

    paths = download(obs, out / "cache")
    lcs = []
    for p in paths:
        try:
            lc = read_fits_lc(p)
            if lc and lc["tic"] in set(keep):
                lcs.append(lc)
        except Exception as e:
            print(f"  skip {os.path.basename(p)}: {e}")
    print(f"Screening {len(lcs)} light curves ...", flush=True)
    run(lcs, stars, args, out)


if __name__ == "__main__":
    main()
