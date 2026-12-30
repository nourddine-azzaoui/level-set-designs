"""Repeatability check. Usage: python -m stpa.check [name ...]

Runs again the first runs (same seeds) of each study and compares them, row by row, with the
saved files of results/. The saved files are not modified. Without a name: four studies, in a few
minutes. Names: those of stpa.experiments, and "nonsequential" (which writes in results/quick).
"""
import os
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from .experiments import OUT, experiments, run

FAST = ["example1", "example2", "fields", "hybrid"]
KEY = ["func", "strategy", "rep", "setting", "n"]
VAL = ["Qarea", "Qvalue", "Qdist", "sigma", "kappa"]
TOL = 1e-4


def nonsequential():
    """Values of the criteria (the efficiency factors also depend on the number of starting designs)."""
    subprocess.run([sys.executable, "-m", "stpa.nonsequential", "--quick"], check=True, stdout=subprocess.DEVNULL)
    k = ["n", "criterion", "method", "rep"]
    a, b = (pd.read_csv(d / "efficiency.csv") for d in (OUT / "quick", OUT))
    m = a.merge(b, on=k, how="left", suffixes=("", "_saved"))
    d = float((m.value / m.value_saved - 1).abs().max())
    ok = m.value_saved.notna().all() and d < TOL
    print(f"nonsequential {len(m)} designs  largest relative difference {d:.1e}  {'reproduced' if ok else 'DIFFERENT'}", flush=True)
    return not ok


def main():
    todo, bad = experiments(True), 0
    with Pool(int(os.environ.get("STPA_WORKERS", os.cpu_count() or 1))) as pool:
        for name in sys.argv[1:] or FAST:
            if name == "nonsequential":
                bad += nonsequential()
                continue
            t = time.time()
            new = pd.DataFrame([r for rows, _ in pool.imap(run, todo[name]) for r in rows])
            old = pd.read_csv(OUT / f"{name}.csv", dtype={"setting": str}, keep_default_na=True)
            new["setting"], old["setting"] = new.setting.astype(str), old.setting.fillna("").astype(str)
            m = new.merge(old, on=KEY, how="left", suffixes=("", "_saved"), indicator=True)
            missing = int((m._merge != "both").sum())
            diff = 0.0
            for v in [v for v in VAL if v in new and v in old]:
                a, b = m[v].astype(float), m[f"{v}_saved"].astype(float)
                missing += int((a.isna() != b.isna()).sum())
                diff = max(diff, float(np.nanmax(np.abs(a - b))) if (a - b).notna().any() else 0.0)
            ok = missing == 0 and diff < TOL
            bad += not ok
            print(f"{name:12s} {len(todo[name]):4d} runs {len(m):6d} rows  largest difference {diff:.1e}"
                  f"  {'reproduced' if ok else f'DIFFERENT ({missing} unmatched)'}  ({time.time() - t:.0f} s)", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
