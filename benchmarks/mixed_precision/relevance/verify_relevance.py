#!/usr/bin/env python3
"""Recompute PREREG-rebase-relevance-1's readings and decisions from relbench_c878f63_pro6000.csv.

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


def main():
    rows = list(csv.DictReader(open(os.path.join(HERE, "relbench_c878f63_pro6000.csv"))))
    fails = []
    cells = {}
    for r in rows:
        cells.setdefault((r["mol"], r["xc"]), []).append(r)
    if len(cells) != 9 or len(rows) != 72:
        fails.append(f"expected 9 cells / 72 runs, got {len(cells)} / {len(rows)}")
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
    for k, want in EXPECTED_GEOMEAN.items():
        got = geo.get(k)
        line = f"{k[0]:8s} {k[1]:5s} geomean {got:.3f} (expected {want:.3f})" if got else f"{k}: missing"
        print(line)
        if got is None or round(got, 3) != want:
            fails.append(line)
    d1v = min(geo[("r2scan", "S/M")], geo[("b3lyp", "S/M")])
    d1 = "STILL RELEVANT" if d1v >= 1.25 else "MARGINAL" if d1v >= 1.10 else "NOT RELEVANT"
    d2v = geo[("wb97m-v", "U/Mv")]
    d2 = "RETAIN AS A QUESTION" if d2v >= 1.10 else "WITHDRAW"
    print(f"D1 = {d1} ({d1v:.3f});  D2 = {d2} ({d2v:.3f})")
    if (d1, d2) != (EXPECTED_D1, EXPECTED_D2):
        fails.append("a decision does not reproduce")
    for f in fails:
        print("FAIL", f)
    print(f"{len(rows)} runs, {len(EXPECTED_GEOMEAN)} geomeans, 2 decisions: "
          f"{'all reproduced' if not fails else f'{len(fails)} FAIL'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
