# Efficient spatial designs for targeted regions or level set detection: simulations

Code and results of the simulations of the paper by S. Coly, P. Druilhet and N. Azzaoui (manuscript STPA-D-26-00037, *Statistical Papers*, revised version).

| Folder | Content |
|---|---|
| `stpa` | Python code: model, criteria and selection of the points (`core.py`), test functions (`functions.py`), sequential studies (`experiments.py`), non-sequential designs (`nonsequential.py`), tables, figures and repeatability check |
| `results` | One CSV file per study: one row per run and per number of points, and the final designs (JSON) |
| `tables`, `figures` | Tables and figures of the paper, built from `results` |
| `tests` | Unit tests of the formulas |

## Installation

Python 3.10 or later is needed.

```
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

On Windows, replace `.venv/bin/python` by `.venv\Scripts\python` here and below. `requirements-lock.txt` gives the exact versions used for the last check (Python 3.13, Linux). The code has not been tested on Windows or macOS.

## Check the repeatability

```
.venv/bin/python -m pytest -q
.venv/bin/python -m stpa.check
```

`stpa.check` runs again the first runs of four studies with the same seeds and compares every score with the saved files, in a few minutes. Give names to check other studies, for instance `python -m stpa.check covariance joint nonsequential`. The names are in the table below.

## Rebuild the figures and tables, or all the results

```
.venv/bin/python -m stpa.figures
.venv/bin/python -m stpa.tables
.venv/bin/python -m stpa.experiments example1
.venv/bin/python -m stpa.experiments
.venv/bin/python -m stpa.nonsequential
```

The first two commands use the saved results and take about a minute. The last two recompute everything and overwrite `results`: about 75 minutes and 15 minutes on 4 processors. The environment variable `STPA_WORKERS` sets the number of parallel processes (about 0.5 GB of memory each, more for `grid`). All random numbers have fixed seeds.

| Paper | Study names |
|---|---|
| Section 5.4, Figs. 4 and 5 | `example1` |
| Section 5.5, Figs. 6 to 8, Table 1 | `example2`, `hybrid` |
| Section 5.6, Fig. 8, Table 1 | `fields`, `hybrid` |
| Section 5.7, Tables 2 to 4 | `covariance`, `noise`, `prior`, `group`, `grid` |
| Section 5.8, Fig. 9 | `dimension` |
| Section 5.9, Table 5 | `joint`, `joint_ml`, `joint_dim` |
| Section 7, Figs. 10 to 12 | module `stpa.nonsequential` |

## Settings

The threshold is T = 0.85. The Matern parameters (sigma, nu, kappa) are (0.3, 0.7, 0.4) for Example 1, (0.4, 0.7, 0.7) for Example 2 and the 50 random fields, and (0.7, 0.7, 0.2) for the non-sequential designs, unless a study changes them.

The simulated field of Example 2 is in `stpa/data/example2.csv`. 

Names of the strategies in the files: `MCls`, `ICls`, `GRls` (weight of the paper), `MCW`, `ICW`, `GRW` (weight of Picheny et al., 2010), `IC1` (unweighted integrated variance), `HYB5` and `HMC5` (hybrid strategies starting with GR or MC), `JCls` (joint criterion), `SUR` (stepwise uncertainty reduction).
