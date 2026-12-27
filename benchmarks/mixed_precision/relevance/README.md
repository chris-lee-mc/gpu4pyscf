# Relevance on upstream master: XC + K against stock, and our VV10 against upstream #1109

## r10: repeated on `b104d7d` (2026-12-27)

Upstream moved 17 commits past `c878f63`. #1124 rewrote the Rys int3c2e kernels behind the stock
DF build, and #1117 replaced #1109's per-SCF VV10 attribute with a global
`__config__.mixed_precision` switch. So D1 was measured again on the new base, pre-registered (`PREREG-r10.md`, the port plan's r10 section), with the same molecules, settings, gates and decision rule.

- Fork `96b7c21c` (the three-commit series, `mixed-precision-xck-on-b104d7d`) on `b104d7d`; run
  `52048478425`; one RTX PRO 6000 Blackwell Workstation, built from source; idle board power
  80.6 W (uncontended).
- Arms `M` and `S` only, r2SCAN and B3LYP only. The wB97M-V arms needed our withdrawn VV10 policy;
  D2 is not measured here. Upstream's switch was set off explicitly on every run and read back off
  the object (`FULL_DOUBLE` on all 36); no VV10 kernel ran.

| stock / ours (`S/M`) | paracetamol | propranolol | celecoxib | geomean | on `c878f63` |
|---|---|---|---|---|---|
| r2SCAN | 1.771 | 1.660 | 1.745 | **1.725** | 1.724 |
| B3LYP | 1.713 | 1.754 | 1.838 | **1.767** | 1.757 |

- **D1 = STILL RELEVANT** (min 1.725 ≥ 1.25). All 36 runs converged, |ΔE| vs stock ≤ 7.7e-12 Ha in
  the same pair, cycles identical across arms.
- Files: `relbench_b104d7d_pro6000.csv` (36 runs), `g4psrc_r10_pro6000-relbench-novv10.json` (the
  pod record), `harness/g4psrc_relbench_r10.py` (the script as run: the functional set is a
  parameter, and the VV10 mode is read back off upstream's new switch). `verify_relevance.py`
  checks both datasets.

## The original run on `c878f63` (2026-12-16)

**Why this exists.** By December 2026, upstream had moved 105 commits past the base of the
October validation (`9af748a`). Two of those changes bear on this proposal:
- **#1109** added an emulated VV10 kernel, `VV10EmulationMode.FFLOAT_CONSERVATIVE`, with the same
  goal as our VV10 component.
- **#967 and #970** reworked DF, which moves the stock time our FP32 K is measured against.

So before the proposal was revised, one pre-registered run answered two questions. The protocol,
decision rules and predictions are in `PREREG-rebase-relevance-1.md`, written before the run. The
RESULT is at its end.

**What ran.**
- Fork `e868ca78` on `c878f63`. That is the four-commit series with VV10. The XC + K and AO-cache
  code it measures is identical in the three-commit series now proposed.
- One RTX PRO 6000 Blackwell Workstation (sm_120), built from source, in run `49718282156`.
- Idle board power was 79.6 W, so the run counts as uncontended.
- def2-mTZVPP / def2-TZVPP-JKFIT, grids level 3 with `prune=None`, `conv_tol=1e-9`.
- Paracetamol, propranolol and celecoxib; three pairs per cell, pair 0 cold and pairs 1–2 warm.
- **Arms:**
  - `M`: our best policy for the functional;
  - `Mv`: our VV10 component alone;
  - `U`: upstream's `FFLOAT_CONSERVATIVE`;
  - `S`: stock FP64.
- Which VV10 kernel ran was *observed*, by counting calls to upstream's two C entry points, not
  inferred from the arm.

**Result.** Geometric mean of the per-molecule ratios of warm median walls:

| | r2SCAN | B3LYP | wB97M-V |
|---|---|---|---|
| stock / ours (`S/M`) | **1.724** | **1.757** | 2.655 |
| stock / upstream #1109 (`S/U`) | | | 3.809 |
| upstream / ours-VV10-only (`U/Mv`) | | | **0.690** |

- **D1 = STILL RELEVANT.** The bar was ≥ 1.25 on min(r2SCAN, B3LYP), and the reading is 1.724.
- **D2 = WITHDRAW.** The bar was ≥ 1.10 on `U/Mv`, and the reading is 0.690. Upstream's mode is
  about 1.45× faster than our component.
- All 72 runs converged. Each run's energy is within 5.5e-12 Ha of stock in the same pair, and the
  cycle counts are identical across arms.

**Files**
- `relbench_c878f63_pro6000.csv`: one row per run (72): cell, pair, arm, wall, energy, cycles, and
  the observed VV10 kernel counts.
- `g4psrc_r8_pro6000-relbench.json`: the pod's full record (gates, settings, records).
- `harness/g4psrc_relbench.py`: the measurement script as run.
- `verify_relevance.py`: recomputes every number above, both decisions, and the per-run gates it
  can check from the CSV. It is stdlib only and exits 0 only if everything reproduces.
