# TESS variable-star search

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25392258.svg)](https://doi.org/10.5281/zenodo.25392258)

> **V1.6 (25 Dec 2026): two more stars that Gaia DR4 lists only as POSSIBLE variables.**
> - **TIC 238712323** (Gaia DR3 5513395336869856128): a multiperiodic δ Scuti star, P1 = 0.16132 d (6.199 c/d, 3.87 h), with further modes at 8.475 and 10.589 c/d. First confirmation, periods and type. See `results/TIC238712323/checks.txt`.
> - **Eclipsing binary, P = 0.32982 d**, found in the light curve of TIC 238546082 but most likely on its neighbour 3" away, Gaia DR4 5514647818046321664 (G 13.7, flagged POSSIBLE; the TIC star itself is NON_VARIABLE). TESS cannot separate the two stars. See `results/TIC238546082/checks.txt`.
>
> **Clarification (V1.6):** "not in Green+ 2023" in earlier versions means not among their ellipsoidal candidates. Their all-targets results table (J/MNRAS/522/29/table2) includes TIC 238567825, 238712323 and 238546082 with low scores; for TIC 238546082 it records the same 0.3296 d period.
>
> **V1.5 (22 Dec 2026): TIC 238567825, a δ Scuti star.** First confirmation of variability, period (0.07943 d = 1.91 h, plus a second mode at 14.116 c/d) and type for a star that Gaia DR4 lists only as a POSSIBLE variable. Not in any other catalogue, SIMBAD or the literature. See `results/TIC238567825/checks.txt`.
>
> **V1.3 (20 Dec 2026): first periods and types for five known variables.** Gaia DR4 (2 Dec 2026) flags these stars as variable but gives no class or period. From TESS: three δ Scuti stars (TIC 269069179, 269564720, 269336622), one likely α² CVn star (TYC 8143-2928-1) and one of uncertain type (TYC 8143-2597-1). See `results/candidates_2026-12-20/checks.txt`.
>
> **Correction (V1.3) to V1.2:** TIC 269402330 is not a new variable either; Gaia DR4 flags it as variable (no class or period) and resolves it into two stars 0.5" apart. Its two TESS periods remain unpublished.
>
> **Correction (V1.1):** the V1.0 claim that TYC 8143-3220-1 is a new variable was wrong. Its period was already published by the TESS All-Sky Rotation Survey (TARS; Boyle, Bouma & Mann 2026, arXiv:2603.05586). See *Status* below.

**Cite as:** Harris, W. O., III (2026). *TESS variable-star search* (V1.6). Zenodo. https://doi.org/10.5281/zenodo.25392258 (all versions; V1.1: 10.5281/zenodo.25429105) (ORCID [0009-0009-2484-0112](https://orcid.org/0009-0009-2484-0112))

**Write-up:** [Hunting for new variable stars in NASA TESS data: one false start, three confirmations, one candidate](https://willowombat.github.io/blog/astronomy/2026/12/19/tess-variable-stars-candidate/) (blog post, 19 Dec 2026); follow-up: [First overnight survey of TESS data](https://willowombat.github.io/blog/astronomy/2026/12/20/tess-first-night-survey/) (20 Dec 2026)

A personal project, started in December 2026 by W. O. Harris III, that searches public NASA TESS
full-frame-image light curves (QLP and TESS-SPOC HLSPs from MAST) for variable stars that aren't
yet catalogued.

## Scripts (`scripts/`)

| Script | What it does |
|---|---|
| `tess_variable_screen.py` (v2.4) | Downloads light curves for a sky field, detrends them, and runs Lomb-Scargle and BLS period searches. It flags systematics (13.7 d orbit alias, periods shared across many stars, long periods, broken light curves) and cross-matches VSX, Gaia DR3 variability and ASAS-SN (falling back to VizieR mirrors when CDS is down). Writes ranked candidates. |
| `pixel_check.py` (v3) | Uses TESSCut cutouts to map where in the pixels the variability is. It reports ON TARGET only if the amplitude map peaks on the star, which rules out a neighbour blending in. |
| `pipeline.py` | **Runs everything for one field in a single command:** screen, then shortlist (drops systematics-flagged stars, stars already in TARS, TESS-era literature catalogues or classified in Gaia DR4 and those whose period isn't seen in 2+ sectors, then keeps the top 10), then pixel-check the shortlist, then characterize the stars that pass. Writes `REPORT.txt` summarizing what was kept and rejected and why. |
| `night_run.py` | **Unattended overnight survey.** Runs pipeline.py on field after field, nearest to the start field first. Resumes each night where it stopped, starts no new field after 5:00 but lets the running one finish, trims downloaded data, and writes `survey/NIGHT_<date>.txt` plus a running `survey/all_passed.csv`. **Faint-signal lane and reserved places (from 22 Dec 2026):** stars too faint to stand out in any single sector are searched again with the periodograms of all their sectors averaged (`--stack-min 25`, the night-run default; simulated noise with per-sector systematics reaches z ≈ 18, a 0.3 ppt signal in 6 sectors ≈ 29). Detections are labelled `faint (stacked)`. The pixel check also always takes up to 3 eclipse-like and 3 faint candidates beyond the top 10 (`--eb-slots`, `--faint-slots`), because those are where Gaia is weakest. The night summary tags `NEW?`, `POSS?` (Gaia DR4 POSSIBLE only), `NBR?` (a Gaia DR4 variable in the same TESS pixel), `P/T?` and `RETRY` (pixel check couldn't run). **Discovery mode (default from 20 Dec 2026):** stars Gaia DR4 already flags VARIABLE are skipped before downloading, so the search time goes on stars that could be new (`--include-gaia-variables` turns this off). Started at 10 pm by the systemd timer in `systemd/` (see `systemd/INSTALL.md`). |
| `tars.py` | Local lookup in the TARS rotation catalogue. Run `tars.py --download` once (136 MB); pipeline.py then drops candidates that TARS already lists at the same period. |
| `two_period.py` | Finds and measures a second, simultaneous period (e.g. two spotted stars in one unresolved system). Used by characterize.py, which flags such stars `TWO PERIODS`. |
| `characterize.py` | Measures the period in each sector, the epoch of maximum, the magnitude range and a suggested type (ROT/GDOR/DSCT), and writes a VSX-ready spreadsheet and evidence plots. |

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

### Candidates and what happened to them

| TIC | Other IDs | Period here | TARS (Boyle+ 2026) | Status |
|---|---|---|---|---|
| 238270031 | TYC 8143-3220-1, Gaia DR3 5514464573266445824 | 1.5388 d | 1.5376 d | **already published** (independent confirmation) |
| 238315138 | TYC 8143-457-1, Gaia DR3 5514447294621017344 | 1.3738 d | 1.3558 d | **already published** |
| 269477297 | Gaia DR3 5517061624033271680, Alessi 34 member | 0.3715 d | 0.3716 d | **already published** |
| **269402330** | Gaia DR3 5517063857417850368 (RUWE 7.0, ~900 pc) | **0.5278 d + 0.6208 d, both present together** | not listed (inside the TARS selection, but no adopted period) | **known variable (Gaia DR4), periods unpublished**; Gaia DR4 resolves it into two stars 0.5" apart, as expected for two spotted stars |

Lesson: TARS (about 1 million stars with T < 16 within 500 pc) is not in VizieR or SIMBAD yet, so it has to be checked
directly. `tars.py` does this locally, and the survey now targets stars beyond 500 pc.

## Overnight survey, 19-20 Dec 2026 (14 fields, stars beyond 500 pc)

18 stars passed the pixel check. Four turned out to be already published in Kliapets+ 2025
(a TESS pulsator catalogue the pipeline didn't check yet; it does now), one was light from a
4.6 mag neighbour, and three were too weak. Five remain that nobody has published a period for. **All five are flagged variable in Gaia DR4** (released 2 Dec 2026, checked directly in the ESA archive because it isn't in VizieR or SIMBAD yet), but without a class or period, so these are first periods and types, not new variables:

| TIC | Other ID | Suggested type | Period (d) | Amplitude (TESS mag) | Gaia DR4 |
|---|---|---|---|---|---|
| 269069179 | CD-49 3160 | δ Scuti | 0.1695 | 0.005 | VARIABLE, no class/period |
| 269338729 | TYC 8143-2597-1 | α² CVn or binary (uncertain) | 1.0396 | 0.009 | VARIABLE, no class/period |
| 269564720 | TYC 8143-2309-1 | δ Scuti | 0.0595 | 0.006 | VARIABLE, no class/period |
| 269336622 | TYC 8143-2167-1 | δ Scuti | 0.0843 | 0.004 | VARIABLE, no class; rotation 31.8 d (unrelated) |
| 269182082 | TYC 8143-2928-1 | α² CVn (SIMBAD: chemically peculiar star) | 0.8285 | 0.004 | VARIABLE, no class/period |

Details, all checks done, and the dropped stars: `results/candidates_2026-12-20/`.

Pipeline changes after this run: reject stars next to a much brighter neighbour; count
OFF-target pixel sectors at any period; merge same-period blend pairs; δ Scuti type; drop
stars already in TESS-era catalogues (Kliapets+ 2025, Prsa+ 2022, Green+ 2023, Fetherolf+ 2023);
VSX remarks now say when SIMBAD couldn't be checked; candidates are checked against Gaia DR4 in the ESA archive
(classified or same-period stars dropped, VARIABLE-only stars kept and labelled "P/T?" in the night summary).
Since 27 Dec 2026: candidates whose period matches (1x, 2x or 0.5x, within 1%) a catalogued variable 2"-90" away
(VSX, Gaia DR3 eclipsing binaries, ASAS-SN, Gaia DR4 rotation/EB periods) are dropped as leaked light from that
neighbour; matches are listed in each field's `known_neighbour_check.txt`.
Since 28 Dec 2026: a Gaia DR4 VARIABLE star 21"-45" away that is about as bright as the target or brighter
(G <= Tmag + 1.5) also gives the NBR? tag, with or without a published period.

### Status / to do

- [x] Screening, systematics rejection, catalogue cross-match
- [x] Pixel-level contamination check
- [x] Characterization (`results/vsx/`)
- [ ] Full VizieR all-catalogue + arXiv/ADS check (waiting for CDS Strasbourg to come back online)
- [x] Literature check (SciX/ADS: no papers found, Dec 2026)
- [x] Archived on Zenodo, DOI 10.5281/zenodo.25392259 (Dec 18, 2026)
- [x] Found prior publication in TARS (Dec 19, 2026); record corrected in V1.1 (DOI 10.5281/zenodo.25429105)
- [x] TIC 269402330: two-period candidate archived in V1.2 (Dec 19, 2026)
- [x] TIC 269402330: full VizieR all-catalogue check, clean (Dec 19, 2026)
- [x] TIC 269402330: SIMBAD check, no entry (Dec 20, 2026)
- [x] Five stars from the 19-20 Dec survey archived in V1.3 (Dec 20, 2026)
- [x] Gaia DR4 check (Dec 20, 2026): all six flagged variable, none classified or with a period; now in the pipeline
- [x] SIMBAD check for the V1.3 stars: none listed as variable (Dec 20, 2026)
- [x] TIC 238567825: all checks done, archived in V1.5 (Dec 22, 2026)
- [x] TIC 238712323 and the TIC 238546082 eclipsing binary: checks done, archived in V1.6 (Dec 25, 2026); SIMBAD and VizieR all-catalogue search to repeat when the services return
- [ ] Paper on TIC 238567825 for OEJV (in preparation)
- [ ] Submit periods/types for all six, TIC 238567825, TIC 238712323 and the TIC 238546082 binary to VSX when VSX 2.0 opens (mid-2027)
- [ ] Survey beyond 500 pc (outside TARS) for more new variables (VSX registration closed Dec 14, 2026; waiting for VSX 2.0, planned mid-2027)
