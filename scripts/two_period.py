#!/usr/bin/env python3
"""
two_period.py  -  detect and measure a second period in a star's TESS light curves

Some stars (often unresolved binaries of two spotted stars) show two independent periods
at once, and which one dominates can change from year to year. A single-period analysis
then sees a "period jump". This fits both periods together in every sector (iterative
pre-whitening with 2-harmonic models) and reports both.

Used by characterize.py (TWO PERIODS quality flag); can also be run by hand:
  python two_period.py --results survey/f_ra119.300_dec-50.000 --tic 269402330 --p1 0.53 --p2 0.62
"""

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _fit(t, f, P):
    w = 2 * np.pi / P
    A = np.vstack([np.sin(w * t), np.cos(w * t), np.sin(2 * w * t), np.cos(2 * w * t), np.ones_like(t)]).T
    co, *_ = np.linalg.lstsq(A, f, rcond=None)
    return co, A @ co


def _peak(t, f, P0, frac=0.06):
    from astropy.timeseries import LombScargle
    fr = np.linspace(1 / (P0 * (1 + frac)), 1 / (P0 * (1 - frac)), 3000)
    return 1 / fr[np.argmax(LombScargle(t, f).power(fr))]


def joint_fit(t, f, p1, p2, iters=3):
    """Fit two periods near p1 and p2 together. Returns dict with both periods, amplitudes,
    formal period errors and the residual noise."""
    a, b = p1, p2
    for _ in range(iters):
        a = _peak(t, f - _fit(t, f, b)[1], p1)
        b = _peak(t, f - _fit(t, f, a)[1], p2)
    ca, ma = _fit(t, f - _fit(t, f, b)[1], a)
    cb, mb = _fit(t, f - _fit(t, f, a)[1], b)
    rms = float(np.std(f - ma - mb))
    n, span = t.size, float(t[-1] - t[0])
    amp = lambda c: math.hypot(c[0], c[1])
    err = lambda P, A: math.sqrt(6 / n) / (math.pi * span) * rms / A * P * P if A > 0 else np.nan
    return dict(p1=a, amp1=amp(ca), p1_err=err(a, amp(ca)), p2=b, amp2=amp(cb), p2_err=err(b, amp(cb)),
                noise=rms * math.sqrt(2 / n), coef1=ca, coef2=cb)


def find_second(secs, p_main, min_frac=0.6):
    """Look for a consistent second period: remove p_main in each sector, take the strongest
    residual peak between 0.5x and 2x p_main (away from p_main and its harmonics), and accept
    it if the same period (within 3%) is significant in at least min_frac of the sectors.
    Returns (p2, n_sectors_with_it, n_sectors) or None."""
    from astropy.timeseries import LombScargle
    cands = []
    for d in secs.values():
        t, f = d["t"], d["f"]
        r = f - _fit(t, f, p_main)[1]
        fr = np.linspace(1 / (2 * p_main), 1 / (0.5 * p_main), 8000)
        pw = LombScargle(t, r).power(fr)
        P = 1 / fr
        bad = np.zeros_like(P, bool)
        for k in (1, 2, 0.5):
            bad |= np.abs(P - p_main * k) / (p_main * k) < 0.04
        pw[bad] = 0
        cands.append((P[np.argmax(pw)], pw.max()))
    good = [p for p, w in cands if w > 0.05]
    if len(good) < 2:
        return None
    best, nbest = None, 0
    for p in good:
        n = sum(abs(q - p) / p < 0.03 for q in good)
        if n > nbest:
            best, nbest = p, n
    if nbest >= max(2, min_frac * len(secs)):
        return float(np.median([q for q in good if abs(q - best) / best < 0.03])), nbest, len(secs)
    return None


def analyse(secs, p1, p2):
    rows = []
    for s, d in sorted(secs.items()):
        r = joint_fit(d["t"], d["f"], p1, p2)
        r.update(sector=s, t_mid=0.5 * (d["t"][0] + d["t"][-1]))
        rows.append(r)
    return pd.DataFrame(rows)


def plot(png, tic, secs, df, title_extra=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tess_variable_screen import _bin

    best = df.sort_values("amp2", ascending=False).iloc[0]
    d = secs[int(best["sector"])]
    t, f = d["t"], d["f"]
    P1, P2 = float(best["p1"]), float(best["p2"])
    only1 = f - _fit(t, f, P2)[1]
    only2 = f - _fit(t, f, P1)[1]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle(f"TIC {tic}: two periods  P1 = {df['p1'].median():.4f} d,  P2 = {df['p2'].median():.4f} d"
                 f"{title_extra}", fontsize=11)
    for a, y, P, lab in ((ax[0], only1, P1, "P1 (P2 removed)"), (ax[1], only2, P2, "P2 (P1 removed)")):
        ph = (t / P) % 1
        o = np.argsort(ph)
        bx, by = _bin(ph[o], y[o] * 1e3, 0.025)
        a.plot(ph, y * 1e3, ",", color="0.6")
        a.plot(ph + 1, y * 1e3, ",", color="0.6")
        a.plot(bx, by, "o", ms=3, color="tab:red")
        a.plot(bx + 1, by, "o", ms=3, color="tab:red")
        lim = np.nanpercentile(np.abs(y * 1e3), 99)
        a.set(ylim=(-lim, lim), xlabel="Phase", ylabel="relative flux (ppt)",
              title=f"Sector {int(best['sector'])}: folded at {lab} = {P:.4f} d")
    yr = 2019 + (df["t_mid"] - 1468) / 365.25
    ax[2].scatter(yr, df["p1"], s=12 + 6 * df["amp1"] * 1e3, color="tab:blue", label="P1 (size = amplitude)")
    ax[2].scatter(yr, df["p2"], s=12 + 6 * df["amp2"] * 1e3, color="tab:orange", label="P2 (size = amplitude)")
    ax[2].set(xlabel="Year", ylabel="Period (d)", title="Both periods in every sector")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)


def main():
    import characterize as c
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--tic", required=True)
    ap.add_argument("--p1", type=float, required=True)
    ap.add_argument("--p2", type=float, required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or Path(a.results) / "vsx")
    out.mkdir(parents=True, exist_ok=True)
    secs = c.load_sectors(Path(a.results) / "cache", a.tic)
    df = analyse(secs, a.p1, a.p2)
    df.drop(columns=["coef1", "coef2"]).to_csv(out / f"TIC{a.tic}_two_periods.csv", index=False)
    plot(out / f"TIC{a.tic}_two_periods.png", a.tic, secs, df)
    print(df[["sector", "p1", "amp1", "p2", "amp2"]].round(5).to_string(index=False))
    print(f"P1 = {df['p1'].median():.4f} d, P2 = {df['p2'].median():.4f} d -> {out}")


if __name__ == "__main__":
    main()
