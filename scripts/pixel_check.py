#!/usr/bin/env python3
"""
pixel_check.py  -  is the variability really coming from your star?

A TESS pixel is 21 arcseconds wide, so light from neighbouring stars mixes into every
star's light curve. A variable neighbour can make an innocent star look variable. This tool
downloads a small cutout of TESS pixels around a candidate (from NASA's TESSCut service),
measures how strongly EACH pixel varies at the candidate's period, and shows where that
variation is centred:

  - centred on your star            -> the signal is your star's (good)
  - centred on a neighbouring star  -> the neighbour is the real variable (reject, or submit
                                       the neighbour instead if it's unknown)

Usage (Spyder console):
  %run pixel_check.py --candidates results/candidates.csv --tics 238270031 238315138 238235159
  %run pixel_check.py --tic 238270031 --ra 120.11204 --dec -49.84378 --period 1.546

Options:
  --sectors 61 88   which sectors to use (default: the two most recent available)
  --size 15         cutout size in pixels (15 x 15 = about 5 arcmin across)
  --out pixel_checks  output folder

Outputs, per star and sector:
  pixel_checks/TIC<id>_s<sector>.png   four panels:
     1. the TESS image with your star (red) and neighbours (circles) marked
     2. the variability map: how strongly each pixel varies at the period
     3. the light curve folded at the period, from the pixels around your star
     4. the same from the pixels around the brightest neighbour, for comparison
  pixel_checks/summary.csv   one line per star and sector with the verdict
"""

import argparse
import math
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
PIX_AS = 21.0   # TESS pixel scale, arcsec


class Heartbeat:
    """Spinner with elapsed time while something slow runs."""
    FRAMES = "|/-\\"

    def __init__(self, label):
        self.label, self._stop, self._t0 = label, threading.Event(), time.time()

    def _spin(self):
        i = 0
        while not self._stop.wait(0.25):
            el = int(time.time() - self._t0)
            print(f"\r  {self.FRAMES[i % 4]} {self.label}  [{el // 60}:{el % 60:02d}]      ",
                  end="", flush=True)
            i += 1

    def __enter__(self):
        self._th = threading.Thread(target=self._spin, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join()
        el = int(time.time() - self._t0)
        print(f"\r  {'done' if exc[0] is None else 'stopped'}: {self.label}  "
              f"[{el // 60}:{el % 60:02d}]      ", flush=True)
        return False


# --------------------------------------------------------------------------------------
# Core analysis (pure numpy, testable offline)
# --------------------------------------------------------------------------------------

def _segments(t, gap=0.5):
    breaks = np.where(np.diff(t) > gap)[0] + 1
    return np.split(np.arange(t.size), breaks)


def detrend_cube(t, cube):
    """Remove a quadratic per continuous segment from every pixel (slow drifts only)."""
    out = np.full_like(cube, np.nan)
    keep = np.zeros(t.size, bool)
    for idx in _segments(t):
        if idx.size < 30 or t[idx[-1]] - t[idx[0]] < 1.0:
            continue
        ts = t[idx]
        inner = (ts > ts[0] + 0.5) & (ts < ts[-1] - 0.5)       # trim ramps
        idx = idx[inner]
        if idx.size < 30:
            continue
        x = t[idx] - t[idx].mean()
        A = np.vstack([np.ones_like(x), x, x * x]).T
        y = cube[idx].reshape(idx.size, -1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        out[idx] = (y - A @ coef).reshape(cube[idx].shape)
        keep[idx] = True
    return t[keep], out[keep]


def amplitude_map(t, cube, period):
    """Semi-amplitude of a sinusoid (+ first harmonic) at `period`, per pixel, in flux units.

    The harmonic lets non-sinusoidal shapes (spots, ellipsoidal binaries) count fully.
    """
    w = 2 * np.pi / period
    A = np.vstack([np.sin(w * t), np.cos(w * t), np.sin(2 * w * t), np.cos(2 * w * t),
                   np.ones_like(t)]).T
    y = cube.reshape(t.size, -1)
    good = np.all(np.isfinite(y), axis=0)
    amp = np.full(y.shape[1], np.nan)
    if good.any():
        coef, *_ = np.linalg.lstsq(A, y[:, good], rcond=None)
        # peak-to-peak of the fitted model / 2
        ph = np.linspace(0, period, 200)
        B = np.vstack([np.sin(w * ph), np.cos(w * ph), np.sin(2 * w * ph), np.cos(2 * w * ph)]).T
        model = B @ coef[:4]
        amp[good] = 0.5 * (model.max(axis=0) - model.min(axis=0))
    return amp.reshape(cube.shape[1:])


def refine_period(t, cube, x, y, p0, frac=0.15):
    """Rotating stars drift in period between years, so re-measure the period for THIS sector
    from the pixels around the star, searching within +/- frac of p0."""
    from astropy.timeseries import LombScargle
    lc = aperture_lc(t, cube, x, y)
    if not np.isfinite(lc).all() or np.nanstd(lc) == 0:
        return p0
    f = np.linspace(1 / (p0 * (1 + frac)), 1 / (p0 * (1 - frac)), 2000)
    pw = LombScargle(t, lc).power(f)
    return float(1 / f[np.argmax(pw)])


def local_maxima(a, min_frac=0.25):
    """(x, y, amplitude) of pixels that are the highest in their 3x3 neighbourhood and at
    least min_frac of the map's peak, strongest first."""
    a = np.nan_to_num(a)
    p = np.pad(a, 1, constant_values=-np.inf)
    ny, nx = a.shape
    neigh = np.stack([p[1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx]
                      for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)])
    m = (a >= neigh.max(axis=0)) & (a >= min_frac * a.max()) & (a > 0)
    yy, xx = np.nonzero(m)
    order = np.argsort(a[yy, xx])[::-1]
    return [(int(xx[i]), int(yy[i]), float(a[yy[i], xx[i]])) for i in order]


def aperture_lc(t, cube, x, y, r=1.5):
    """Sum of pixels within r pixels of (x, y)."""
    ny, nx = cube.shape[1:]
    yy, xx = np.mgrid[0:ny, 0:nx]
    m = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
    return np.nansum(cube[:, m], axis=1)


def verdict(amp, stars):
    """Decide where the variability comes from.

    A real variable makes its own local peak in the variability map at its own position.
    Light leaking from a neighbour does not create a separate peak at your star; it just
    spreads from the neighbour's peak. So: is there a peak at your star?
    Returns (text, (cx, cy) of the strongest peak, star nearest to that peak).
    """
    peaks = local_maxima(amp)
    if not peaks or stars.empty:
        return "no clear signal in the pixels", (np.nan, np.nan), None
    tgt = stars[stars["is_target"]].iloc[0]

    def nearest(x, y):
        d = np.hypot(stars["x"] - x, stars["y"] - y)
        j = int(np.argmin(d.values))
        return stars.iloc[j], float(d.values[j])

    gx, gy, gamp = peaks[0]
    gstar, _ = nearest(gx, gy)
    on_tgt = [(x, y, a) for x, y, a in peaks if np.hypot(x - tgt["x"], y - tgt["y"]) <= 1.2]
    if on_tgt:
        x, y, a = on_tgt[0]
        d_as = np.hypot(x - tgt["x"], y - tgt["y"]) * PIX_AS
        if (x, y) == (gx, gy):
            text = f"ON TARGET: the strongest variability peaks {d_as:.0f}\" from your star"
        else:
            text = (f"ON TARGET: your star has its own variability peak ({d_as:.0f}\" away, "
                    f"{a / gamp:.0%} of the strongest); a stronger variable elsewhere in the "
                    f"cutout is near TIC {gstar['tic']} (Tmag {gstar['Tmag']:.1f})")
        return text, (gx, gy), gstar
    d_tgt = np.hypot(gx - tgt["x"], gy - tgt["y"]) * PIX_AS
    return (f"OFF TARGET: no variability peak at your star; strongest peak is near "
            f"TIC {gstar['tic']} (Tmag {gstar['Tmag']:.1f}), {d_tgt:.0f}\" from your star"), (gx, gy), gstar


# --------------------------------------------------------------------------------------
# Data access
# --------------------------------------------------------------------------------------

def get_cutouts(ra, dec, size, sectors, cache):
    import lightkurve as lk
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    c = SkyCoord(ra * u.deg, dec * u.deg)
    with Heartbeat("finding TESS sectors with full-frame images"):
        sr = lk.search_tesscut(c)
    if len(sr) == 0:
        return []
    secs = [int(str(m).split()[-1]) for m in sr.mission]
    order = np.argsort(secs)[::-1]
    if sectors:
        pick = [i for i in order if secs[i] in set(sectors)]
    else:
        pick = list(order[:2])
    out = []
    for i in pick:
        with Heartbeat(f"downloading {size}x{size} pixel cutout, sector {secs[i]}"):
            tpf = sr[int(i)].download(cutout_size=size, download_dir=str(cache))
        out.append((secs[i], tpf))
    return out


def neighbours(ra, dec, radius_as, target_tmag, dmag=4.0):
    from astroquery.mast import Catalogs
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    with Heartbeat("listing neighbouring stars (TIC)"):
        tic = Catalogs.query_region(SkyCoord(ra * u.deg, dec * u.deg),
                                    radius=radius_as * u.arcsec, catalog="TIC").to_pandas()
    tic = tic[(tic["objType"] == "STAR") & (tic["Tmag"] <= target_tmag + dmag)]
    return tic[["ID", "ra", "dec", "Tmag"]].rename(columns={"ID": "tic"})


def prepare(tpf):
    """Quality-filtered, background-subtracted time and flux cube."""
    t = np.asarray(tpf.time.value, float)
    cube = np.asarray(tpf.flux.value, float)
    q = np.asarray(tpf.quality) == 0
    flat0 = cube.reshape(cube.shape[0], -1)
    # pixels off the detector edge (or dead) are NaN in most frames: blank them out
    good_pix = np.isfinite(flat0[q]).mean(axis=0) > 0.9 if q.any() else np.zeros(flat0.shape[1], bool)
    if not good_pix.any():
        return np.array([]), np.empty((0,) + cube.shape[1:])
    ok = q & np.isfinite(t) & np.all(np.isfinite(flat0[:, good_pix]), axis=1)
    t, cube = t[ok], cube[ok]
    cube.reshape(cube.shape[0], -1)[:, ~good_pix] = 0.0
    if t.size == 0:
        return t, cube
    # background: median of the faintest 20 % of pixels in each frame
    flat = cube.reshape(cube.shape[0], -1)
    thr = np.nanpercentile(np.nanmedian(flat, axis=0), 20)
    bgpix = np.nanmedian(flat, axis=0) <= thr
    bg = np.nanmedian(flat[:, bgpix], axis=1)
    return t, cube - bg[:, None, None]


# --------------------------------------------------------------------------------------
# Plot
# --------------------------------------------------------------------------------------

def make_plot(png, tic, sector, period, t, cube, amp, stars, cx, cy, text, near, med):
    """cube: detrended residuals; med: median background-subtracted image (for display and
    to convert residuals into parts-per-thousand of each aperture's real brightness)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(12, 9.5))
    fig.suptitle(f"TIC {tic}  sector {sector}  P = {period:.4f} d\n{text}", fontsize=11)

    def mark(a):
        for _, s in stars.iterrows():
            if s["is_target"]:
                a.plot(s["x"], s["y"], "r+", ms=16, mew=2.5)
            else:
                a.plot(s["x"], s["y"], "o", mfc="none", mec="cyan", ms=6 + max(0, 14 - s["Tmag"]) * 2)
                a.annotate(f"{s['Tmag']:.1f}", (s["x"], s["y"]), color="cyan", fontsize=7,
                           xytext=(4, 4), textcoords="offset points")
        if np.isfinite(cx):
            a.plot(cx, cy, "x", color="yellow", ms=14, mew=2.5)

    im = ax[0, 0].imshow(np.log10(np.clip(med, 1, None)), origin="lower", cmap="gray")
    mark(ax[0, 0])
    ax[0, 0].set_title("TESS image (log). Red + = your star, circles = neighbours\n"
                       "(labels: TESS mag), yellow x = centre of the variability")
    im2 = ax[0, 1].imshow(amp, origin="lower", cmap="inferno")
    fig.colorbar(im2, ax=ax[0, 1], label="amplitude at P (e-/s)")
    mark(ax[0, 1])
    ax[0, 1].set_title("Variability map: brightest pixels = where the signal comes from")

    def fold(a, x, y, label, color):
        lc = aperture_lc(t, cube, x, y)
        base = float(aperture_lc(np.zeros(1), med[None], x, y)[0])
        rel = lc / base * 1e3 if base > 0 else lc
        ph = ((t - t.min()) / period) % 1
        a.plot(ph, rel, ",", color=color, alpha=0.5)
        a.plot(ph + 1, rel, ",", color=color, alpha=0.5)
        o = np.argsort(ph)
        bins = np.linspace(0, 1, 41)
        bi = np.digitize(ph[o], bins)
        bm = [np.nanmean(rel[o][bi == k]) for k in range(1, 41)]
        bc = 0.5 * (bins[1:] + bins[:-1])
        a.plot(bc, bm, "k-", lw=2)
        a.plot(bc + 1, bm, "k-", lw=2)
        lo, hi = np.nanpercentile(rel, [1, 99])
        a.set(ylim=(lo, hi), xlabel="Phase", ylabel="flux variation (ppt of aperture)", title=label)

    tgt = stars[stars["is_target"]].iloc[0]
    fold(ax[1, 0], tgt["x"], tgt["y"], f"Pixels around your star (TIC {tic})", "tab:red")
    others = stars[~stars["is_target"]]
    if near is not None and not near["is_target"]:
        cmp_star = near
    elif len(others):
        d = np.hypot(others["x"] - tgt["x"], others["y"] - tgt["y"])
        cmp_star = others.assign(d=d).sort_values(["Tmag"]).iloc[0]
    else:
        cmp_star = None
    if cmp_star is not None:
        fold(ax[1, 1], cmp_star["x"], cmp_star["y"],
             f"Pixels around neighbour TIC {cmp_star['tic']} (Tmag {cmp_star['Tmag']:.1f})", "tab:blue")
    else:
        ax[1, 1].set_visible(False)
    fig.tight_layout()
    fig.savefig(png, dpi=100)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def check_star(tic, ra, dec, period, tmag, args, out):
    rows = []
    cutouts = get_cutouts(ra, dec, args.size, args.sectors, out / "cache")
    if not cutouts:
        print(f"  TIC {tic}: no TESS cutouts found")
        return rows
    radius = args.size * PIX_AS / math.sqrt(2) + 10
    nb = neighbours(ra, dec, radius, tmag if np.isfinite(tmag) else 12)
    for sector, tpf in cutouts:
        t, cube = prepare(tpf)
        if t.size < 100:
            print(f"  TIC {tic} sector {sector}: not enough usable data in this cutout, skipped")
            continue
        med = np.nanmedian(cube, axis=0)
        if np.nanmax(med) < 50:          # essentially no starlight: broken or blank cutout
            print(f"  TIC {tic} sector {sector}: cutout has no usable starlight, skipped")
            continue
        t, cube = detrend_cube(t, cube)
        if t.size < 100:
            print(f"  TIC {tic} sector {sector}: too little good data")
            continue
        tx0, ty0 = tpf.wcs.world_to_pixel_values(ra, dec)
        p_sec = refine_period(t, cube, float(tx0), float(ty0), period)
        amp = amplitude_map(t, cube, p_sec)
        px, py = tpf.wcs.world_to_pixel_values(nb["ra"].values, nb["dec"].values)
        stars = nb.assign(x=px, y=py)
        stars = stars[(stars.x > -1) & (stars.x < args.size) & (stars.y > -1) & (stars.y < args.size)].copy()
        tx, ty = tpf.wcs.world_to_pixel_values(ra, dec)
        stars["is_target"] = stars["tic"].astype(str) == str(tic)
        if not stars["is_target"].any():
            stars = pd.concat([stars, pd.DataFrame([dict(tic=str(tic), ra=ra, dec=dec, Tmag=tmag,
                                                          x=float(tx), y=float(ty), is_target=True)])])
        stars = stars.reset_index(drop=True)
        text, (cx, cy), near = verdict(amp, stars)
        png = out / f"TIC{tic}_s{sector}.png"
        make_plot(png, tic, sector, p_sec, t, cube, amp, stars, cx, cy, text, near, med)
        print(f"  TIC {tic} sector {sector} (P this sector = {p_sec:.4f} d): {text}")
        rows.append(dict(tic=tic, sector=sector, period_d=p_sec, verdict=text, plot=png.name))
    return rows


def selftest(out):
    """Simulated cutouts; the verdict must match what was injected."""
    rng = np.random.default_rng(3)
    t = np.arange(0, 27, 200 / 86400)
    t = t[(t < 13) | (t > 14)]
    n = 15
    yy, xx = np.mgrid[0:n, 0:n]

    def psf(x0, y0, flux):
        return flux * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 0.9 ** 2))

    def wave(p, a):
        return (1 + a * np.sin(2 * np.pi * t / p))[:, None, None]

    P = 1.546
    stars = pd.DataFrame([dict(tic="1", Tmag=10.0, x=7.0, y=7.0, is_target=True),
                          dict(tic="2", Tmag=11.5, x=9.2, y=6.1, is_target=False),
                          dict(tic="3", Tmag=9.8, x=3.0, y=11.0, is_target=False)])
    noise = lambda: rng.normal(0, 3, (t.size, n, n)) + 50
    cases = [
        ("neighbour 50\" away varies, your star doesn't", "OFF",
         psf(7, 7, 5000)[None] + psf(9.2, 6.1, 1200)[None] * wave(P, 0.05) + psf(3, 11, 6000)[None] + noise()),
        ("your star varies (6 ppt)", "ON",
         psf(7, 7, 5000)[None] * wave(P, 0.006) + psf(9.2, 6.1, 1200)[None] + psf(3, 11, 6000)[None] + noise()),
        ("your star varies AND a much stronger unrelated variable elsewhere", "ON",
         psf(7, 7, 5000)[None] * wave(P, 0.006) + psf(9.2, 6.1, 1200)[None]
         + psf(3, 11, 6000)[None] * wave(1.9, 0.08) + noise()),
    ]
    allok = True
    for k, (label, want, cube) in enumerate(cases, 1):
        med = np.nanmedian(cube, axis=0) - 50
        tt, cc = detrend_cube(t, cube)
        p_sec = refine_period(tt, cc, 7.0, 7.0, P * 1.03)      # start 3 % off, like a drifting rotator
        amp = amplitude_map(tt, cc, p_sec)
        text, (cx, cy), near = verdict(amp, stars)
        ok = text.startswith(want)
        allok &= ok
        make_plot(out / f"selftest_{k}.png", "1", 0, p_sec, tt, cc, amp, stars, cx, cy, text, near, med)
        print(f"Self-test {k} ({label}):\n   {text}\n   period recovered {p_sec:.4f} (true {P}) -> {'PASS' if ok else 'FAIL'}")
    print("ALL PASS" if allok else "SOME FAILED")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", help="candidates.csv from tess_variable_screen.py")
    ap.add_argument("--tics", nargs="*", help="TIC IDs to check (from --candidates)")
    ap.add_argument("--tic")
    ap.add_argument("--ra", type=float)
    ap.add_argument("--dec", type=float)
    ap.add_argument("--period", type=float)
    ap.add_argument("--tmag", type=float, default=np.nan)
    ap.add_argument("--sectors", type=int, nargs="*")
    ap.add_argument("--size", type=int, default=15)
    ap.add_argument("--out", default="pixel_checks")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.selftest:
        selftest(out)
        return

    jobs = []
    if args.candidates:
        d = pd.read_csv(args.candidates, dtype={"tic": str})
        if args.tics:
            d = d[d["tic"].isin(args.tics)]
        for _, r in d.iterrows():
            jobs.append((r["tic"], r["ra"], r["dec"], r["best_period_d"], r.get("Tmag", np.nan)))
    elif args.tic:
        if None in (args.ra, args.dec, args.period):
            ap.error("--tic needs --ra, --dec and --period")
        jobs.append((args.tic, args.ra, args.dec, args.period, args.tmag))
    else:
        ap.error("give --candidates (with --tics) or --tic/--ra/--dec/--period, or --selftest")

    rows = []
    for tic, ra, dec, period, tmag in jobs:
        print(f"\nTIC {tic}  (P = {period:.4f} d)")
        rows += check_star(str(tic), float(ra), float(dec), float(period), float(tmag), args, out)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    print(f"\nPlots and summary in: {out.resolve()}")


if __name__ == "__main__":
    main()
