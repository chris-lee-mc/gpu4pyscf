#!/usr/bin/env python3
"""Recompute PREREG-rebase-relevance-1's readings and decisions from relbench_c878f63_pro6000.csv,
and r10's repeat of D1 on upstream b104d7d from relbench_b104d7d_pro6000.csv (r2SCAN and B3LYP
only; D2 is not measured there).

Stdlib only. Warm pairs are 1 and 2 (pair 0 is cold and disclosed only); each arm's reading is
the median of its warm walls, each ratio is per molecule, and a decision reads the geometric mean
over the three molecules. Exit 0 only if every number below reproduces the RESULT section and
every run satisfies the per-run gates this file can check (converged, |E - E_S| <= 1e-8 Ha in the
same pair, cycle bands, observed VV10 kernel counts).
"""
import csv
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MOLS = ("paracetamol", "propranolol", "celecoxib")
# The RESULT table (PREREG-rebase-relevance-1.md, run 49718282156), to 3 decimals.
EXPECTED_GEOMEAN = {("r2scan", "S/M"): 1.724, ("b3lyp", "S/M"): 1.757, ("wb97m-v", "S/M"): 2.655,
                    ("wb97m-v", "S/Mv"): 2.627, ("wb97m-v", "S/U"): 3.809,
                    ("wb97m-v", "U/Mv"): 0.690, ("wb97m-v", "U/M"): 0.697}
EXPECTED_D1, EXPECTED_D2 = "STILL RELEVANT", "WITHDRAW"
# r10 (PORT-PLAN-upstream-source-build.md, "r10 RESULT", run 52048478425), to 3 decimals.
DATASETS = (
    {"name": "c878f63 (run 49718282156)", "csv": "relbench_c878f63_pro6000.csv",
     "cells": 9, "runs": 72, "geomean": EXPECTED_GEOMEAN,
     "D1": EXPECTED_D1, "D2": EXPECTED_D2},
    {"name": "b104d7d (r10, run 52048478425)", "csv": "relbench_b104d7d_pro6000.csv",
     "cells": 6, "runs": 36, "geomean": {("r2scan", "S/M"): 1.725, ("b3lyp", "S/M"): 1.767},
     "D1": "STILL RELEVANT", "D2": None},
)


def main():
    fails, nruns, ngeo, ndec = [], 0, 0, 0
    for ds in DATASETS:
        print(f"== {ds['name']}")
        f, n, g, d = check(ds)
        fails += [f"{ds['name']}: {x}" for x in f]
        nruns, ngeo, ndec = nruns + n, ngeo + g, ndec + d
    for f in fails:
        print("FAIL", f)
    print(f"{nruns} runs, {ngeo} geomeans, {ndec} decisions over {len(DATASETS)} datasets: "
          f"{'all reproduced' if not fails else f'{len(fails)} FAIL'}")
    return 1 if fails else 0


def check(ds):
    rows = list(csv.DictReader(open(os.path.join(HERE, ds["csv"]))))
    fails = []
    cells = {}
    for r in rows:
        cells.setdefault((r["mol"], r["xc"]), []).append(r)
    if len(cells) != ds["cells"] or len(rows) != ds["runs"]:
        fails.append(f"expected {ds['cells']} cells / {ds['runs']} runs, got {len(cells)} / {len(rows)}")
    ratios = {}
    for (mol, xc), runs in cells.items():
        by = {(int(r["pair"]), r["arm"]): r for r in runs}
        arms = sorted({r["arm"] for r in runs})
        for (pair, arm), r in by.items():
            s = by[(pair, "S")]
            if r["converged"] != "True":
                fails.append(f"{mol}/{xc} p{pair} {arm}: not converged")
            if abs(float(r["e_tot"]) - float(s["e_tot"])) > 1e-8:
                fails.append(f"{mol}/{xc} p{pair} {arm}: |dE| > 1e-8")
            band = 2 if arm == "U" else 1
            if abs(int(r["cycles"]) - int(s["cycles"])) > band:
                fails.append(f"{mol}/{xc} p{pair} {arm}: cycles outside the band")
            full, emu, cyc = int(r["n_uwe_full"]), int(r["n_uwe_emulated"]), int(r["cycles"])
            ok = {"S": (full >= cyc and emu == 0) if xc == "wb97m-v" else (full == emu == 0),
                  "U": full == 0 and emu >= cyc,
                  "M": (full == 1 and emu == 0) if xc == "wb97m-v" else (full == emu == 0),
                  "Mv": full == 1 and emu == 0}[arm]
            if not ok:
                fails.append(f"{mol}/{xc} p{pair} {arm}: VV10 kernel counts {full}/{emu} wrong")
        med = {a: statistics.median(float(by[(p, a)]["wall_s"]) for p in (1, 2)) for a in arms}
        for num, den in (("S", "M"), ("S", "Mv"), ("S", "U"), ("U", "Mv"), ("U", "M")):
            if num in med and den in med:
                ratios.setdefault((xc, f"{num}/{den}"), {})[mol] = med[num] / med[den]
    geo = {k: math.exp(sum(math.log(v) for v in d.values()) / len(d)) for k, d in ratios.items()}
    for k, want in ds["geomean"].items():
        got = geo.get(k)
        line = f"{k[0]:8s} {k[1]:5s} geomean {got:.3f} (expected {want:.3f})" if got else f"{k}: missing"
        print(line)
        if got is None or round(got, 3) != want:
            fails.append(line)
    try:
        d1v = min(geo[("r2scan", "S/M")], geo[("b3lyp", "S/M")])
    except KeyError:
        return fails + ["D1 cannot be read: an S/M geomean is missing"], len(rows), len(ds["geomean"]), 0
    d1 = "STILL RELEVANT" if d1v >= 1.25 else "MARGINAL" if d1v >= 1.10 else "NOT RELEVANT"
    line = f"D1 = {d1} ({d1v:.3f})"
    d2 = None
    if ds["D2"] is not None:
        d2v = geo.get(("wb97m-v", "U/Mv"))
        if d2v is None:
            return fails + ["D2 cannot be read: U/Mv missing"], len(rows), len(ds["geomean"]), 1
        d2 = "RETAIN AS A QUESTION" if d2v >= 1.10 else "WITHDRAW"
        line += f";  D2 = {d2} ({d2v:.3f})"
    elif any(x == "wb97m-v" for _, x in cells):
        fails.append("a VV10 cell is present where D2 was not measured")
    print(line)
    if (d1, d2) != (ds["D1"], ds["D2"]):
        fails.append("a decision does not reproduce")
    return fails, len(rows), len(ds["geomean"]), 1 if ds["D2"] is None else 2


if __name__ == "__main__":
    sys.exit(main())
