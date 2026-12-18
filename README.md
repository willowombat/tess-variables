# TESS variable-star search

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25392259.svg)](https://doi.org/10.5281/zenodo.25392259)

**Cite as:** Harris, W. O., III (2026). *TESS variable-star search: discovery of a new spotted rotating variable, TYC 8143-3220-1 (TIC 238270031)* (V1.0). Zenodo. https://doi.org/10.5281/zenodo.25392259 (ORCID [0009-0009-2484-0112](https://orcid.org/0009-0009-2484-0112))

A personal project, started in December 2026 by W. O. Harris III, that searches public NASA TESS
full-frame-image light curves (QLP and TESS-SPOC HLSPs from MAST) for variable stars that aren't
yet catalogued.

## Scripts (`scripts/`)

| Script | What it does |
|---|---|
| `tess_variable_screen.py` (v2.4) | Downloads light curves for a sky field, detrends them, and runs Lomb-Scargle and BLS period searches. It flags systematics (13.7 d orbit alias, periods shared across many stars, long periods, broken light curves) and cross-matches VSX, Gaia DR3 variability and ASAS-SN (falling back to VizieR mirrors when CDS is down). Writes ranked candidates. |
| `pixel_check.py` (v3) | Uses TESSCut cutouts to map where in the pixels the variability is. It reports ON TARGET only if the amplitude map peaks on the star, which rules out a neighbour blending in. |
| `pipeline.py` | **Runs everything for one field in a single command:** screen, then shortlist (drops systematics-flagged stars and those whose period isn't seen in 2+ sectors, then keeps the top 10), then pixel-check the shortlist, then characterize the stars that pass. Writes `REPORT.txt` summarizing what was kept and rejected and why. |
| `night_run.py` | **Unattended overnight survey.** Runs pipeline.py on field after field, nearest to the start field first. Resumes each night where it stopped, starts no new field after 5:00 but lets the running one finish, trims downloaded data, and writes `survey/NIGHT_<date>.txt` plus a running `survey/all_passed.csv`. Started at 10 pm by the systemd timer in `systemd/` (see `systemd/INSTALL.md`). |
| `characterize.py` | Measures the period in each sector, the epoch of maximum, the magnitude range and a suggested type (ROT/GDOR), and writes a VSX-ready spreadsheet and evidence plots. |

Environment: Python 3.12 venv (`~/tess-env`) with numpy, scipy, pandas, matplotlib, astropy,
astroquery, lightkurve and (optionally) openpyxl. Run in Spyder with `%run` (not `%runfile`), for example:

```
%run pipeline.py --ra 120.6 --dec -50 --radius 0.25 --tmag-max 13 --max-stars 500 --out results_f2

# or step by step:
%run tess_variable_screen.py --ra 120 --dec -50 --radius 0.25 --tmag-max 13 --max-stars 500
%run pixel_check.py --tics 238270031 238315138
%run characterize.py --results results --tics 238270031 238315138 --discoverer "W. O. Harris III"
```

Each script also has a `--selftest` mode that runs on synthetic data.

The downloaded light curves (`results/cache/`, `pixel_checks/cache/`) are excluded from git.
The scripts download them again when needed.

## First field: RA 120, Dec -50, radius 0.25 deg, Tmag <= 13

* 932 light curves, 110 stars, sectors 7-9, 34-36, 61, 88-89
* 12 matched known variables; 97 unknown stars with a signal
* Rejected after inspection: TIC 238235159 (1.000 d; two separate pixel spots vary, so it's systematic) and
  the 7.2-7.4 d low-amplitude group (systematics)

### Surviving candidates

| TIC | Other IDs | Tmag | Teff | Period | Amplitude | Pixel check |
|---|---|---|---|---|---|---|
| 238270031 | TYC 8143-3220-1, Gaia DR3 5514464573266445824, 2MASS J08002688-4950376 | 11.75 | 6290 K | 1.54 d (wanders 1.52-1.63) | ~11 mmag | ON TARGET (s61, s88) |
| 238315138 | TYC 8143-457-1, Gaia DR3 5514447294621017344, 2MASS J08012571-5000348 | 10.74 | 6606 K | 1.37 d (wanders 1.32-1.38) | ~3.5 mmag | ON TARGET (s88) |

Both are suggested as type ROT, from the period drift and spot-like harmonics. 238315138 is close
to the gamma Dor temperature range, so its type is less certain.

### Status / to do

- [x] Screening, systematics rejection, catalogue cross-match
- [x] Pixel-level contamination check
- [x] Characterization (`results/vsx/`)
- [ ] Full VizieR all-catalogue + arXiv/ADS check (waiting for CDS Strasbourg to come back online)
- [x] Literature check (SciX/ADS: no papers found, Dec 2026)
- [x] Archived on Zenodo, DOI 10.5281/zenodo.25392259 (Dec 18, 2026)
- [ ] Submit to AAVSO VSX (VSX registration closed Dec 14, 2026; waiting for VSX 2.0, planned mid-2027)
