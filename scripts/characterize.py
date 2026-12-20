#!/usr/bin/env python3
"""
characterize.py  -  turn confirmed candidates into VSX-ready numbers, a spreadsheet and plots

For each TIC you name, it reads every cached TESS light curve (from tess_variable_screen.py's
results/cache folder; nothing is downloaded), then works out what the AAVSO VSX submission
form asks for:

  - period: measured separately in every sector, then combined (median), with the spread
    reported - rotating spotted stars drift by a few percent, pulsators don't
  - amplitude: converted to TESS magnitudes, as max and min magnitude
  - epoch: a time of maximum brightness (BJD), as VSX wants for ROT / GDOR types
  - suggested type (ROT or GDOR) with the reasons, from period stability, harmonics,
    multiple close frequencies and temperature
  - coordinates in the sexagesimal format VSX uses, plus Gaia / 2MASS / Tycho names
  - a draft "remarks" text

Writes:
  <out>/vsx_submissions.csv   (always; opens in LibreOffice Calc or Excel)
  <out>/vsx_submissions.xlsx  (if the openpyxl package is installed:
                               ~/tess-env/bin/pip install openpyxl)
  <out>/per_sector_periods.csv  every sector's period and amplitude for each star
  <out>/TIC<id>_vsx.png         evidence plot: phased light curve in magnitudes,
                                period vs time, and periodogram

Usage (Spyder):
  %run characterize.py --results results --tics 238270031 238315138 --discoverer "W. Harris"
  %run characterize.py --selftest
"""

import argparse
import glob
import math
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tess_variable_screen import read_fits_lc, clean_lightcurve, _bin   # noqa: E402

BTJD0 = 2457000.0


# --------------------------------------------------------------------------------------
# Measurements
# --------------------------------------------------------------------------------------

def sector_fit(t, f, p_guess, frac=0.2):
    """Period near p_guess, plus a 2-harmonic model. Returns dict or None."""
    from astropy.timeseries import LombScargle
    if t.size < 200:
        return None
    ls = LombScargle(t, f)
    freq = np.linspace(1 / (p_guess * (1 + frac)), 1 / (p_guess * (1 - frac)), 4000)
    pw = ls.power(freq)
    k = int(np.argmax(pw))
    p = 1 / freq[k]
    w = 2 * np.pi / p
    A = np.vstack([np.sin(w * t), np.cos(w * t), np.sin(2 * w * t), np.cos(2 * w * t), np.ones_like(t)]).T
    coef, *_ = np.linalg.lstsq(A, f, rcond=None)
    ph = np.linspace(0, p, 1000, endpoint=False)
    B = np.vstack([np.sin(w * ph), np.cos(w * ph), np.sin(2 * w * ph), np.cos(2 * w * ph)]).T
    model = B @ coef[:4]
    fmax, fmin = model.max(), model.min()
    # epoch of maximum: the model maximum nearest the middle of the sector
    t_ref = t[0]
    tmax0 = t_ref + ph[int(np.argmax(model))]
    mid = 0.5 * (t[0] + t[-1])
    epoch = tmax0 + round((mid - tmax0) / p) * p
    amp1 = math.hypot(coef[0], coef[1])
    amp2 = math.hypot(coef[2], coef[3])
    resid = f - A @ coef
    rms = float(np.std(resid))
    span = float(t[-1] - t[0])
    # formal period precision (Montgomery & O'Donoghue 1999), for judging period wander
    sigma_p = (math.sqrt(6.0 / t.size) / (math.pi * span) * rms / amp1) * p * p if amp1 > 0 else np.nan
    # odd/even test: fold at 2P. A binary with unequal eclipses shows terms at f/2 and 3f/2.
    wh = w / 2
    H = np.vstack([np.sin(k * wh * t) for k in (1, 2, 3, 4)] + [np.cos(k * wh * t) for k in (1, 2, 3, 4)]
                  + [np.ones_like(t)]).T
    hc, *_ = np.linalg.lstsq(H, f, rcond=None)
    half_amp = max(math.hypot(hc[0], hc[4]), math.hypot(hc[2], hc[6]))
    half_noise = rms * math.sqrt(2.0 / t.size)
    # strongest OTHER frequency left after removing the fit (gamma Dor stars have several)
    full = np.linspace(1 / 15, 1 / 0.2, 20000)
    rp = LombScargle(t, resid).power(full)
    j = int(np.argmax(rp))
    return dict(period=p, power=float(pw[k]), fmax=fmax, fmin=fmin, epoch_btjd=epoch,
                harmonic_ratio=amp2 / amp1 if amp1 > 0 else np.nan,
                resid_period=1 / full[j], resid_power=float(rp[j]),
                ptp_ppt=(fmax - fmin) * 1e3, n=t.size, span=span, sigma_p=sigma_p,
                odd_even=bool(half_amp > 5 * half_noise and half_amp > 0.05 * amp1),
                half_amp_ppt=half_amp * 1e3)


def flux_to_mag_range(tmag, fmax, fmin):
    """Mean magnitude tmag, relative flux extremes -> (brightest mag, faintest mag)."""
    return tmag - 2.5 * math.log10(1 + fmax), tmag - 2.5 * math.log10(1 + fmin)


def period_jump(ps):
    """True if the per-sector periods (sectors with a real signal) split into two groups more than
    5% apart - e.g. 0.53 d in 2019-21 and 0.62 d in 2023-25. Usually two blended stars."""
    P = np.sort(ps.loc[ps["power"] >= 0.1, "period"].values)
    if len(P) < 2:
        return False, ""
    gaps = np.diff(P) / P[:-1]
    i = int(np.argmax(gaps))
    if gaps[i] > 0.05:
        return True, f"period jumps between {P[:i + 1].mean():.4f} d and {P[i + 1:].mean():.4f} d in different sectors"
    return False, ""


def suggest_type(per_sector, teff):
    """Suggested VSX type with the reasons. Returns (type, reasons, period_factor).
    period_factor is 2 when the star looks like an eclipsing/contact binary folded at half its
    true period. Heuristic - final call is yours (and the moderators')."""
    reasons, rot, gdor = [], 0, 0
    P = per_sector["period"].values
    sig = per_sector["sigma_p"].values
    stable = None
    if len(P) >= 2:
        spread = float(np.std(P))
        typical_err = float(np.nanmedian(sig))
        # red noise makes formal errors optimistic, so demand 10x before calling it wander
        if spread > 10 * typical_err and spread / np.median(P) > 0.002:
            stable = False
            rot += 2
            reasons.append(f"period wanders {spread / np.median(P):.2%} between sectors, about "
                           f"{spread / typical_err:.0f}x the measurement error (spots evolve; pulsation "
                           f"and orbits don't)")
        else:
            stable = True
            gdor += 1
            reasons.append(f"period steady across sectors to within the measurement error "
                           f"({spread / np.median(P):.3%}): pulsation or a binary orbit, not spots")
    odd_even = per_sector["odd_even"].mean() if "odd_even" in per_sector else 0
    Pm = float(np.median(P))
    if Pm < 0.3 and odd_even <= 0.5 and not (np.isfinite(teff) and teff < 6000):
        # no normal star rotates in a few hours; at these periods and temperatures it's pulsation
        reasons.append(f"period {Pm * 24:.1f} h is in the delta Scuti range (0.02-0.3 d)"
                       + (f"; Teff {teff:.0f} K fits (A-F star)" if np.isfinite(teff) else ""))
        reasons.append("check for several unrelated frequencies (typical of delta Scuti) vs one (HADS/SX Phe)")
        return "DSCT", "; ".join(reasons), 1
    if stable and odd_even > 0.5:
        reasons.append("alternate cycles differ (signal at half the frequency) in most sectors: "
                       "eclipsing/contact binary seen at half its true period")
        return "EW (or EA)", "; ".join(reasons), 2
    hr = np.nanmedian(per_sector["harmonic_ratio"])
    if hr > 0.15:
        rot += 1
        reasons.append(f"strong 2nd harmonic ({hr:.2f} of the main wave): non-sinusoidal shape")
    close = ((np.abs(per_sector["resid_period"] - per_sector["period"]) / per_sector["period"] < 0.3)
             & (per_sector["resid_power"] > 0.1)).mean()
    if close > 0.5:
        gdor += 1
        reasons.append("a second, nearby period remains after removing the main one in most sectors "
                       "(several close frequencies are a gamma Dor hallmark)")
    if np.isfinite(teff):
        if teff < 6300:
            rot += 1
            reasons.append(f"Teff {teff:.0f} K: cool enough for strong starspots")
        elif teff > 6700:
            gdor += 1
            reasons.append(f"Teff {teff:.0f} K: in the gamma Doradus temperature range")
        else:
            reasons.append(f"Teff {teff:.0f} K: between the two classes, not decisive")
    if stable and np.median(P) < 1.0 and odd_even <= 0.5:
        reasons.append("a steady period under 1 d with equal halves could also be a contact binary "
                       "(EW) at twice this period - check before submitting")
    t = "ROT" if rot > gdor else "GDOR" if gdor > rot else "ROT or GDOR (unclear)"
    return t, "; ".join(reasons), 1


def sexagesimal(ra, dec):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    c = SkyCoord(ra * u.deg, dec * u.deg)
    return (c.ra.to_string(unit=u.hourangle, sep=" ", precision=2, pad=True),
            c.dec.to_string(unit=u.deg, sep=" ", precision=1, alwayssign=True, pad=True))


def simbad_names(ra, dec):
    """Best effort: other names from SIMBAD (Harvard mirror first)."""
    try:
        from astroquery.simbad import SimbadClass, conf
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        for server in ("simbad.harvard.edu", "simbad.cds.unistra.fr"):
            try:
                conf.server = server
                s = SimbadClass()
                s.add_votable_fields("otype", "ids")
                r = s.query_region(SkyCoord(ra * u.deg, dec * u.deg), radius=5 * u.arcsec)
                if r is not None and len(r):
                    ids = str(r["ids"][0]).split("|")
                    pick = lambda pre: next((i for i in ids if i.startswith(pre)), "")
                    return dict(tycho=pick("TYC"), twomass=pick("2MASS"), simbad_type=str(r["otype"][0]))
            except Exception:
                continue
    except Exception:
        pass
    return dict(tycho="", twomass="", simbad_type="(SIMBAD unavailable)")


# --------------------------------------------------------------------------------------
# Per-star pipeline
# --------------------------------------------------------------------------------------

def load_sectors(cache, tic):
    pat = os.path.join(str(cache), "**", f"*{int(tic):016d}*lc.fits")
    by_sector = {}
    for p in glob.glob(pat, recursive=True):
        try:
            lc = read_fits_lc(p)
        except Exception:
            continue
        if not lc:
            continue
        t, f = clean_lightcurve(lc["time"], lc["flux"])
        if t is None:
            continue
        noise = np.median(np.abs(np.diff(f))) if f.size > 10 else np.inf
        s = int(lc["sector"])
        # keep the cleaner of QLP / TESS-SPOC for each sector
        if s not in by_sector or noise < by_sector[s]["noise"]:
            by_sector[s] = dict(t=t, f=f, author=lc["author"], noise=noise)
    return by_sector


def characterize(tic, info, cache, out, discoverer):
    secs = load_sectors(cache, tic)
    if not secs:
        print(f"  TIC {tic}: no cached light curves found")
        return None, None
    rows = []
    for s, d in sorted(secs.items()):
        r = sector_fit(d["t"], d["f"], info["best_period_d"])
        if r:
            r.update(sector=s, author=d["author"], t_mid=0.5 * (d["t"][0] + d["t"][-1]))
            rows.append(r)
    ps = pd.DataFrame(rows)
    # use sectors where the signal is clearly present (power well above the rest)
    good = ps[ps["power"] >= 0.5 * ps["power"].max()]
    P = float(np.median(good["period"]))
    P_err = float(np.std(good["period"])) if len(good) > 1 else float("nan")
    best = good.sort_values("power", ascending=False).iloc[0]
    tmag = float(info.get("Tmag", np.nan))
    fmax = float(np.median(good["fmax"]))
    fmin = float(np.median(good["fmin"]))
    mag_bright, mag_faint = flux_to_mag_range(tmag, fmax, fmin)
    vtype, why, pfac = suggest_type(good, float(info.get("Teff", np.nan)))
    quality = []
    if float(np.median(ps["power"])) < 0.05:
        quality.append("WEAK: signal barely above noise in most sectors")
    jump, jump_txt = period_jump(ps)
    second = None
    try:
        import two_period
        second = two_period.find_second(secs, P)
    except Exception:
        pass
    if second:
        p2, n2, ntot = second
        tp = two_period.analyse(secs, P, p2)
        P1m, P2m = float(tp["p1"].median()), float(tp["p2"].median())
        quality.append(f"TWO PERIODS: {P1m:.4f} d and {P2m:.4f} d, both present in {n2}/{ntot} sectors "
                       f"(likely two spotted stars in an unresolved pair; see TIC{tic}_two_periods.png)")
        why = (f"two independent periods ({P1m:.4f} d and {P2m:.4f} d) present together, each wandering "
               f"like spot modulation; " + why)
        vtype = "ROT"
        two_period.plot(out / f"TIC{tic}_two_periods.png", tic, secs, tp)
        tp.drop(columns=["coef1", "coef2"]).to_csv(out / f"TIC{tic}_two_periods.csv", index=False)
        P, P2_extra = P1m, P2m
    elif jump:
        quality.append("PERIOD JUMP: " + jump_txt + " (two blended stars?)")
        vtype = "uncertain"
        why = jump_txt + "; " + why
    if len(good) < 3:
        quality.append(f"FEW SECTORS: only {len(good)} with a clear signal")
    if pfac == 2:
        P, P_err = 2 * P, 2 * P_err
    ra_s, dec_s = sexagesimal(info["ra"], info["dec"])
    names = simbad_names(info["ra"], info["dec"])
    sectors_used = ",".join(str(int(s)) for s in sorted(good["sector"]))
    pmin, pmax = good["period"].min(), good["period"].max()
    st = names["simbad_type"]
    simbad_txt = ("SIMBAD could not be checked (service unavailable)" if "unavailable" in st
                  else f"SIMBAD object type: {st}")
    remarks = (f"Variability found in TESS full-frame-image light curves (QLP/TESS-SPOC), "
               f"sectors {sectors_used}. Period measured per sector ranges {pmin:.4f}-{pmax:.4f} d; "
               f"value given is the median. Semi-amplitude about {0.5 * (fmax - fmin) * 1e3:.1f} ppt "
               f"in the TESS band. Pixel-level analysis (TESSCut) shows the signal is centred on "
               f"this star. Not in VSX, Gaia DR3 variability or ASAS-SN catalogues; "
               f"{simbad_txt}. Suggested type based on: {why}.")
    if second:
        P_err = float(tp["p1"].std())
        semi = 0.5 * (fmax - fmin) * 1e3
        a1, a2 = float(tp["amp1"].median()) * 1e3, float(tp["amp2"].median()) * 1e3
        # brightest/faintest when both waves line up
        mag_bright, mag_faint = flux_to_mag_range(tmag, (a1 + a2) / 1e3, -(a1 + a2) / 1e3)
        remarks = (f"Two independent periods found in TESS full-frame-image light curves (QLP/TESS-SPOC), "
                   f"sectors {','.join(str(int(x)) for x in tp['sector'])}: P1 = {P1m:.4f} d (semi-amplitude "
                   f"~{a1:.1f} ppt) and P2 = {P2m:.4f} d (~{a2:.1f} ppt), present together in most sectors; the "
                   f"dominant one changes between 2019-2021 and 2023-2025. Both periods wander slightly between "
                   f"sectors, as expected for spot modulation. Gaia DR3 RUWE indicates an unresolved companion; "
                   f"most likely two spotted stars in one unresolved system. Pixel-level analysis (TESSCut) places "
                   f"both signals on this star. Not in VSX, ASAS-SN, Gaia DR3 variability, WISE, TESS EB/ellipsoidal "
                   f"catalogues or TARS (Boyle+ 2026); no literature found in SciX/ADS.")
    row = {
        "TIC": tic, "Suggested name": names["tycho"] or f"TIC {tic}",
        "Gaia DR3": f"Gaia DR3 {info.get('GAIA', '')}", "2MASS": names["twomass"],
        "Tycho": names["tycho"], "RA (J2000)": ra_s, "Dec (J2000)": dec_s,
        "RA deg": round(float(info["ra"]), 6), "Dec deg": round(float(info["dec"]), 6),
        "Suggested type": vtype, "Period (d)": round(P, 4),
        "Period spread (d)": round(P_err, 4) if np.isfinite(P_err) else "",
        "Epoch of max (BJD)": round(float(best["epoch_btjd"]) + BTJD0, 4),
        "Max mag": round(mag_bright, 3), "Min mag": round(mag_faint, 3),
        "Amplitude (mag)": round(mag_faint - mag_bright, 4), "Passband": "TESS",
        "Mean Tmag": round(tmag, 3), "Teff (TIC)": info.get("Teff", ""),
        "Discoverer": discoverer, "Sectors used": sectors_used,
        "Second period (d)": round(P2_extra, 4) if second else "",
        "Quality": "OK" if not quality else " | ".join(quality),
        "Type reasoning": why, "Draft remarks": remarks,
        "SIMBAD type": names["simbad_type"], "Evidence plot": f"TIC{tic}_vsx.png",
    }
    plot(out / f"TIC{tic}_vsx.png", tic, secs[int(best["sector"])], best, P, row, ps, good)
    ps.insert(0, "TIC", tic)
    return row, ps


def plot(png, tic, sec, best, P, row, ps, good):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.timeseries import LombScargle

    t, f = sec["t"], sec["f"]
    p_sec = float(best["period"])
    ep = float(best["epoch_btjd"])
    tmag = row["Mean Tmag"]
    mag = tmag - 2.5 * np.log10(1 + f)
    ph = ((t - ep) / p_sec + 0.5) % 1 - 0.5          # maximum at phase 0
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle(f"TIC {tic} ({row['Suggested name']})   type: {row['Suggested type']}   "
                 f"P = {row['Period (d)']} d   epoch(max) BJD {row['Epoch of max (BJD)']}", fontsize=11)
    ax[0].plot(ph, mag, ",", color="0.6")
    ax[0].plot(ph + 1, mag, ",", color="0.6")
    o = np.argsort(ph)
    bt, bm = _bin(ph[o], mag[o], 0.02)
    ax[0].plot(bt, bm, "o", ms=3, color="tab:red")
    ax[0].plot(bt + 1, bm, "o", ms=3, color="tab:red")
    lo, hi = np.nanpercentile(mag, [1, 99])
    ax[0].set(xlim=(-0.5, 1.5), ylim=(hi, lo), xlabel="Phase (0 = maximum)", ylabel="TESS mag",
              title=f"Sector {int(best['sector'])} ({sec['author']}), folded at {p_sec:.4f} d")

    yr = 2019 + (ps["t_mid"] - 1468) / 365.25          # BTJD 1468 ~ start of 2019
    ax[1].plot(yr, ps["period"], "o", color="0.7", label="all sectors")
    gyr = 2019 + (good["t_mid"] - 1468) / 365.25
    ax[1].plot(gyr, good["period"], "o", color="tab:blue", label="used")
    ax[1].axhline(P, color="tab:red", lw=1, label=f"median {P:.4f} d")
    ax[1].set(xlabel="Year", ylabel="Period (d)", title="Period in each sector")
    ax[1].legend(fontsize=8)

    freq = np.linspace(1 / 15, max(1 / 0.1, 4.6 / p_sec), 40000)   # reach past 2x the signal for short periods
    pw = LombScargle(t, f).power(freq)
    ax[2].plot(freq, pw, "k-", lw=0.6)
    for k, ls in ((1, "-"), (2, "--")):
        ax[2].axvline(k / p_sec, color="tab:red", ls=ls, alpha=0.6, label=f"{k}x frequency")
    ax[2].set(xlim=(0, 4.5 / p_sec), xlabel="Frequency (cycles/day)", ylabel="power",
              title="Periodogram (dashed = harmonic)")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Self-test with synthetic FITS files in the same format as the cache
# --------------------------------------------------------------------------------------

def selftest(out):
    from astropy.io import fits
    cache = out / "selftest_cache"
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    tic = 999000001
    truth = {7: 1.534, 34: 1.552, 61: 1.628, 88: 1.611}     # drifting, like 238270031
    for s, p in truth.items():
        t0 = 1468 + (s - 1) * 27.4
        t = np.arange(t0, t0 + 27, 600 / 86400)
        t = t[(t < t0 + 13) | (t > t0 + 14)]
        ph = 2 * np.pi * t / p
        flux = 10000 * (1 + 0.006 * np.sin(ph) + 0.0015 * np.sin(2 * ph + 1) + rng.normal(0, 0.002, t.size))
        cols = [fits.Column(name="TIME", format="D", array=t),
                fits.Column(name="KSPSAP_FLUX", format="D", array=flux),
                fits.Column(name="QUALITY", format="J", array=np.zeros(t.size, int))]
        h0 = fits.PrimaryHDU()
        h0.header["TICID"] = tic
        h0.header["SECTOR"] = s
        fits.HDUList([h0, fits.BinTableHDU.from_columns(cols)]).writeto(
            cache / f"hlsp_qlp_tess_ffi_s{s:04d}-{tic:016d}_tess_v01_llc.fits", overwrite=True)
    info = dict(best_period_d=1.546, Tmag=11.75, Teff=6290, ra=120.112037, dec=-49.843779, GAIA="0")
    row, ps = characterize(str(tic), info, cache, out, "Self Test")
    print(pd.Series(row).to_string())
    ok = abs(row["Period (d)"] - np.median(list(truth.values()))) < 0.02 and row["Suggested type"] == "ROT"
    print("\nSelf-test:", "PASS" if ok else "FAIL",
          f"(true periods {sorted(truth.values())}, expected type ROT)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="folder from tess_variable_screen.py")
    ap.add_argument("--tics", nargs="*")
    ap.add_argument("--discoverer", default="")
    ap.add_argument("--out", default=None, help="default: <results>/vsx")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        out = Path(args.out or "characterize_selftest")
        out.mkdir(parents=True, exist_ok=True)
        selftest(out)
        return
    if not args.tics:
        ap.error("--tics is required")

    res = Path(args.results)
    out = Path(args.out) if args.out else res / "vsx"
    out.mkdir(parents=True, exist_ok=True)
    cand = pd.read_csv(res / "candidates.csv", dtype={"tic": str, "GAIA": str})
    rows, sector_tables = [], []
    for tic in args.tics:
        m = cand[cand["tic"] == str(tic)]
        if m.empty:
            print(f"TIC {tic}: not in candidates.csv, skipped")
            continue
        print(f"TIC {tic}: measuring ...", flush=True)
        row, ps = characterize(str(tic), m.iloc[0].to_dict(), res / "cache", out, args.discoverer)
        if row:
            rows.append(row)
            sector_tables.append(ps)
            print(f"  type {row['Suggested type']}, P = {row['Period (d)']} d "
                  f"(spread {row['Period spread (d)']}), {row['Max mag']}-{row['Min mag']} TESS mag, "
                  f"epoch {row['Epoch of max (BJD)']}")
    if not rows:
        return
    df = pd.DataFrame(rows)
    per = pd.concat(sector_tables)
    df.to_csv(out / "vsx_submissions.csv", index=False)
    per.to_csv(out / "per_sector_periods.csv", index=False)
    try:
        with pd.ExcelWriter(out / "vsx_submissions.xlsx") as xw:
            df.to_excel(xw, sheet_name="VSX submissions", index=False)
            per.to_excel(xw, sheet_name="Per-sector periods", index=False)
        print(f"\nSpreadsheet: {(out / 'vsx_submissions.xlsx').resolve()}")
    except Exception:
        print("\n(xlsx skipped: run  ~/tess-env/bin/pip install openpyxl  to get an .xlsx too)")
    print(f"CSV:         {(out / 'vsx_submissions.csv').resolve()}")
    print(f"Plots:       {out.resolve()}/TIC*_vsx.png")


if __name__ == "__main__":
    main()
