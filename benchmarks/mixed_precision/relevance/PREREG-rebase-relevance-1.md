# PREREG-rebase-relevance-1: is the mixed-precision series still worth proposing on upstream `c878f63`?

**Status 2026-12-16: PRE-REGISTERED.** Written before the dispatch it governs. Changes go only in
dated amendments above the RESULT section, written before the dispatch they govern.

## Why

On 2026-12-16 upstream master is `c878f6370b7f6f9118cf18a933133ae17271312c`, 105 commits past our
October base `9af748a`. Two of those commits change the case for the series.

- **#1109** (`c878f63`, merged 2026-12-16, henryw7; approved by sunqm) adds an opt-in
  mixed-precision VV10 kernel: `VV10EmulationMode.FFLOAT_CONSERVATIVE`, selected through the private
  attribute `mf._vv10_emulation_mode`.
  - It is a CUDA pair sum with a 3-D Hilbert sort and a certified near/far split by an energy upper
    bound: far pairs in FP32, near pairs in float-float (`ffloat.cuh`).
  - Its stated contract is a per-step SCF energy error down to 1e-10. Its own tests allow ≤ 2 extra
    SCF cycles and a 1e-6 gradient difference.
  - It does the job of our VV10 component (`vv10_mixed.py`: FP32 pair sum, then a df64 tail, then an
    FP64 certificate), but in compiled code, maintained upstream, and with no SCF-phase state. Unlike
    ours, it composes with anything.
- **#967/#970** rework DF task granularity and derivative batching. That moves the stock DF-K time
  that our FP32 K is measured against.

Our numbers so far were measured on the v1.8.1 port (fork `63af0568`). On this base none of them is
current.

## What is measured

- **Fork:** `chris-lee-mc/gpu4pyscf`, branch `mixed-precision-upstream-on-c878f63` @
  `84b03bf5ff2d502980d5f72433eb60c9afc9c1a6`.
  - This is the October series rebased onto `c878f6370b7f6f9118cf18a933133ae17271312c`, with our
    VV10 component kept *beside* upstream's: `nr_nlc_vxc` takes both `vv10_emulation_mode` and
    `vv10_kernel`.
  - The branch refuses the two together.
- **Validated first:** the same commit passes r8 (PORT-PLAN-upstream-source-build.md) before this
  measurement is read. If r8 fails, this measurement is not quoted.
- **Profile:** `pro6000-relbench`, G1–G4 then G10, one RTX PRO 6000 Blackwell Workstation Edition
  (sm_120), a source build of the base tree's libraries used for both trees.

**Settings.** As every campaign since PREREG-rfcbench-0:
- def2-mTZVPP / def2-TZVPP-JKFIT, grids level 3 with `prune=None`;
- `conv_tol=1e-9`, `max_cycle=60`, `density_fit()`, closed-shell RKS;
- paracetamol, propranolol and celecoxib, from the committed geometries.

**Arms.**

| arm | family | what runs |
|---|---|---|
| `M` | mixed | our best policy for the functional, as in the r7 trio: r2SCAN `MixedPrecision(xc=True, ao_cache_fp64=True)`; B3LYP `(xc=True, k=True, xc_switch_tol=3e-4, k_switch_tol=1e-3, ao_cache_fp64=True)`; wB97M-V `(vv10=True, ao_cache_fp64=True)` |
| `Mv` | mixed | wB97M-V only: `MixedPrecision(vv10=True)`, our VV10 component alone, no AO cache |
| `U` | stock | wB97M-V only: no policy, `mf._vv10_emulation_mode = VV10EmulationMode.FFLOAT_CONSERVATIVE` (upstream #1109) |
| `S` | stock | no policy, `VV10EmulationMode.FULL_DOUBLE` |

Cells and run order:
- r2SCAN and B3LYP cells run `M, S`; wB97M-V cells run `M, Mv, U, S`.
- Each cell runs three pairs. Pair 0 is cold and disclosed only; pairs 1 and 2 are warm.
- Within a pair, every non-stock arm runs before stock. That order biases against every claim.
- Every run is a fresh molecule and a fresh SCF object. Its SCF is timed between two device
  synchronisations. No gradient is run.

**Which VV10 kernel ran is observed, not inferred.** For each run, upstream's two entry points
(`VXC_vv10nlc_fock_eval_UWE` and `…_emulated`) are wrapped with call counters.

## Gates (per run, fail closed)

**Every run:**
- converged;
- wall finite and > 0;
- the settings read back as above;
- `_vv10_emulation_mode` reads back as the arm's.

**Kernel counters:**
- r2SCAN and B3LYP: no VV10 kernel calls.
- `U`: emulated ≥ cycles, FP64 = 0.
- `S` (wB97M-V): FP64 ≥ cycles, emulated = 0.
- `M`/`Mv`: emulated = 0 and FP64 = exactly 1, which is our certificate.

**Stock runs** carry no policy and no record.

**Mixed runs:**
- the recorded policy is the arm's;
- an FP64 tail;
- r2SCAN and B3LYP: at least one FP32 XC call;
- B3LYP: at least one FP32 K call and a recorded full rebuild;
- wB97M-V: FP32 VV10 calls, then a df64 tail, and no FP64 VV10 call;
- the VV10 certificate is ok, with every rel ≤ 1e-10 and denlc ≤ 1e-11 Ha;
- AO cache tier as asked: `fp64+fp32` for r2SCAN/B3LYP `M`, `fp64` for wB97M-V `M`, none for `Mv`.

**Against `S`, same pair:**
- |E_arm − E_S| ≤ 1e-8 Ha;
- |cycles_arm − cycles_S| ≤ 1, or ≤ 2 for `U`. Upstream's own test allows 2.

**Per cell:** ngrids, naux and nao are identical across runs.

A gate FAIL is a finding and is not re-run. One infrastructure re-run is allowed (no sentinel, a
pod that exits, an NVML or install error, or `out.txt` empty). A capacity miss (no PRO 6000, no pod
created) is not a run and may be re-dispatched.

**Quotability.** Idle board power is read before the first cell.
- Above 200 W, the pod was **CONTENDED**, and its ratios are reported but not quoted as speed-ups.
- Unreadable power is **CONTENTION-UNKNOWN**, and is reported as such.

## Decisions

Both decisions are read on warm medians of the SCF wall, as a geometric mean over the three
molecules. Each is UNDECIDED unless every cell it reads passed every gate.

**D1.** *Does the FP32 XC / DF-K mode still pay on the new base?* Read `S/M` for r2SCAN and for
B3LYP, and take the smaller of the two:
- **≥ 1.25: STILL RELEVANT.** Propose XC/K as planned, with the speed table re-measured on this
  base.
- **≥ 1.10 and < 1.25: MARGINAL.** The RFC asks whether a gain of this size is worth the code.
- **< 1.10: NOT RELEVANT.** The XC/K proposal is withdrawn.

**D2.** *Is our VV10 component still worth proposing next to upstream's?* Read `U/Mv`, upstream's
emulated wall over ours (> 1 means ours is faster):
- **≥ 1.10: RETAIN AS A QUESTION.** The RFC reports the margin and asks whether maintainers want
  it. It is not proposed as code alongside #1109.
- **< 1.10: WITHDRAW.** Our VV10 component (commit 2 of the series) is dropped. The series becomes
  XC/K plus the AO cache, and any VV10 text in the RFC points at #1109.

Both cases of D2 are disclosed but not gated: `S/U`, upstream's own gain; `S/Mv`; and `U/M`, ours
with the AO cache.

**Predictions** (disclosed, never gated):
- r2SCAN `S/M` in [1.40, 1.90], and B3LYP in [1.40, 2.00]. On v1.8.1, with the same settings, the
  24-molecule ladder gave 1.66 and 1.78.
- wB97M-V `S/U` in [1.5, 3.5].
- wB97M-V `U/Mv` in [0.7, 1.3]. We have no prior for #1109's speed, so this band is wide.

## Caps

| mol | xc | cap |
|---|---|---|
| paracetamol | r2scan | 250 s |
| propranolol | r2scan | 250 s |
| celecoxib | r2scan | 250 s |
| paracetamol | b3lyp | 250 s |
| propranolol | b3lyp | 250 s |
| celecoxib | b3lyp | 250 s |
| paracetamol | wb97m-v | 450 s |
| propranolol | wb97m-v | 1000 s |
| celecoxib | wb97m-v | 1400 s |

Caps total 4350 s, within G10's 4500 s. With the 4200 s build cap and about 400 s of install and
clone, that stays below the launcher's WORK_CAP (9240 s).

The cap sizes come from r7's single-run walls on this card:
- wB97M-V stock: 20.6, 73.0 and 97.4 s;
- B3LYP stock: ≤ 12.7 s;
- r2SCAN stock: ≤ 15.1 s.

## Harness

New: `.github/scripts/g4psrc_relbench.py` (the plan, the judge and the GPU half), G10 in
`g4psrc_pod.py`, profile `pro6000-relbench` in both tables and in the workflow, and host tests in
`tests/test_g4psrc_relbench.py`. Every gate there is shown able to fail on fake records, and the
plan is pinned against this file.

### Amendment 1 (2026-12-16, before any G10 dispatch): the fork SHA moves to `e868ca7`

- The first r8 `pro6000-lock` reading of `84b03bf` failed G6 on a test defect: one new test's spy
  unpacked `_vv10nlc`'s arguments four ways, and upstream now passes five.
- The fix is one commit that touches only that test file: fork
  `e868ca78e9f687a21a0784ec8c85dbd03d5c826b`.
- The library code measured here is byte-identical to `84b03bf`'s: `git diff 84b03bf e868ca7`
  touches only `gpu4pyscf/dft/tests/`.
- G10 is dispatched on `e868ca7`, and only after r8 passes on it.
- No arm, cell, gate, band, prediction or decision rule changes.

## RESULT

### Run 1 (2026-12-16): **D1 = STILL RELEVANT, D2 = WITHDRAW**; every cell passed every gate

- **Run `49718282156`**, `RUN_ID=49718282156-1-c760c871` (line 2 checked). Sentinel
  `ci-results/g4psrc-<engine sha12>-pro6000-relbench.txt` on ci-bus, `STATUS=PASS`.
- Fork `e868ca7`, base `c878f63`, RTX PRO 6000 Blackwell Workstation (sm_120), SECURE.
- r8 `pro6000-lock` had passed on the same fork commit first (run `49702569025`).
- **Quotability:** idle board power was 79.6 W, so the run was not contended. It is quotable.
- **Gates:** 0 problems in all nine cells. All runs converged, with identical cycle counts across arms
  in every pair, `U` included. |E − E_S| ≤ 5.5e-12 Ha.
- **Kernel counters, observed:**
  - `S`: 13/13/14 FP64 VV10 calls and 0 emulated.
  - `U`: 0 FP64 and 13/13/14 emulated.
  - `M`/`Mv`: exactly 1 FP64 call (the certificate) and 0 emulated.
  - r2SCAN/B3LYP: none.
- **Install (environmental, ungated):** the wheelhouse missed again (`t_dl=1801s`,
  `t_install=945s`).

Warm medians of SCF wall (s), and ratios:

| cell | S | M | Mv | U | S/M | S/U | U/Mv |
|---|---|---|---|---|---|---|---|
| paracetamol r2SCAN | 4.43 | 2.50 | | | 1.772 | | |
| propranolol r2SCAN | 10.64 | 6.40 | | | 1.661 | | |
| celecoxib r2SCAN | 14.91 | 8.57 | | | 1.741 | | |
| paracetamol B3LYP | 1.88 | 1.12 | | | 1.681 | | |
| propranolol B3LYP | 6.21 | 3.57 | | | 1.741 | | |
| celecoxib B3LYP | 12.29 | 6.63 | | | 1.854 | | |
| paracetamol wB97M-V | 20.35 | 7.90 | 8.02 | 5.75 | 2.576 | 3.541 | 0.717 |
| propranolol wB97M-V | 72.12 | 25.01 | 25.21 | 16.19 | 2.884 | 4.456 | 0.642 |
| celecoxib wB97M-V | 96.26 | 38.24 | 38.53 | 27.47 | 2.518 | 3.504 | 0.713 |

Geometric means:

| ratio | r2SCAN | B3LYP | wB97M-V |
|---|---|---|---|
| S/M | 1.724 | 1.757 | 2.655 |
| S/Mv | | | 2.627 |
| S/U | | | 3.809 |
| U/Mv | | | 0.690 |
| U/M | | | 0.697 |

**D1.** min(1.724, 1.757) = 1.724 ≥ 1.25, so **STILL RELEVANT**.
- The FP32 XC / DF-K mode pays on `c878f63` about as it did on v1.8.1, where the 24-molecule
  ladder gave 1.66 and 1.78 and the three-molecule defaults gave 1.58 and 1.64.

**D2.** U/Mv = 0.690 < 1.10, so **WITHDRAW**.
- Upstream's #1109 `FFLOAT_CONSERVATIVE` is about 1.45× *faster* than our VV10 component, which
  reads 0.64–0.72 per molecule.
- It also has no FP32 phase, no switch and no certificate call.
- Our VV10 commit is dropped from the series. The RFC points at #1109 for VV10.

**Predictions:** both D1 predictions held. Both wB97M-V predictions missed, and the misses say the
same thing: we under-predicted upstream.
- `S/U` came out at 3.81, above the [1.5, 3.5] band.
- `U/Mv` came out at 0.69, just under the [0.7, 1.3] band.
