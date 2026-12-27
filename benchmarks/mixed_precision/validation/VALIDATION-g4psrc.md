# GPU validation of the master-based code branch, built from source (g4psrc)

The branch proposed upstream was validated on upstream master with gpu4pyscf **built from
source**. That is `chris-lee-mc/gpu4pyscf@mixed-precision-upstream-novv10-on-c878f63` since r9;
earlier it was `mixed-precision-upstream` and its `-on-<base>` heads. The cards were:
- sm_120 on one RTX PRO 6000 Blackwell Workstation Edition, r1–r9;
- in r4–r9, also sm_70 on one Tesla V100-SXM2-16GB. The protocol,
gates, profiles and pre-dispatch sections are in the engine repository:
`docs/upstream/PORT-PLAN-upstream-source-build.md`, in `chris-lee-mc/gpu-conformer-engine`.

The method is one build and two trees:
- gpu4pyscf's CUDA libraries are built once, from the base commit, with
  `-DCUDA_ARCHITECTURES=<arch>-real`, then copied byte for byte into the branch tree. The branch
  changes only `.py` files, and the pod checks this.
- Stock master and the branch then run the same tests with the same libraries.
- The released wheel is uninstalled first, and every test run records which tree it imported.

## Runs

| run | fork commit | upstream master | profile (card; packages after the lock) | result |
|---|---|---|---|---|
| r1 (`37723300240`) | `5b9c87c0` | `eef5f5b3` | PRO 6000; the lock | PASS: regression 43/43 on both trees, 49/49 new tests, trio \|ΔE\| ≤ 5.9e-12 Ha |
| r2 (`37881608304`) | `122e2d5e` | `82bc7028` | PRO 6000; the lock | PASS: regression 44 passed + 1 skipped on both trees, 49/49, \|ΔE\| ≤ 6.8e-12 Ha |
| r3 (`38017282503`) | `ac4c668e` | `c1a6e371` | PRO 6000; the lock | PASS: regression 44 passed + 1 skipped on both trees, 49/49, \|ΔE\| ≤ 6.4e-12 Ha |
| r4 `pro6000-lock` (`38022477235`) | `4d2f3de4` | `c1a6e371` | PRO 6000; the lock (pyscf 2.14.0, cupy 14.1.1, libxc 0.8.1, no cutensor) | PASS G1–G8: regression 44 passed + 1 skipped on both trees, 50/50, \|ΔE\| ≤ 5.9e-12 Ha |
| r4 `pro6000-pyscf28` (`38023769024`) | `4d2f3de4` | `c1a6e371` | PRO 6000; upstream's `requirements.txt`, then pyscf 2.8.0 and libxc 0.8.1 (cupy 13.4.1, scipy 1.15.3, cutensor 2.2.0) | PASS G1–G8: regression 44 passed + 1 skipped on both trees, 50/50, \|ΔE\| ≤ 2.7e-12 Ha |
| r4 `v100-ci` (`38024957471`) | `4d2f3de4` | `c1a6e371` | Tesla V100-SXM2-16GB (sm_70, `70-real`); upstream's `requirements.txt`, then libxc 0.9.0 (pyscf 2.14.0, cupy 13.4.1, cutensor 2.2.0) | PASS G1–G7; G8 skipped by profile, no verdict. Regression 44 passed + 1 failed on both trees (upstream's own, below); 50/50 new tests in 133 s |
| r5 superseded (`38194143624`) | `3d9de5d7` | `e1020c32` | PRO 6000; the lock | PASS G1–G8: regression 44 passed + 1 skipped on both trees, 50/50, \|ΔE\| ≤ 7.7e-12 Ha. **Superseded**: the head before the review fixes; no record banked |
| r5 `pro6000-lock` (`38198811227`) | `d642f3da` | `e1020c32` | PRO 6000; the lock (pyscf 2.14.0, cupy 14.1.1, libxc 0.8.1, no cutensor) | PASS G1–G8: regression 44 passed + 1 skipped on both trees, 56/56 in 136 s, \|ΔE\| ≤ 5.9e-12 Ha, cycles identical, VV10 certificate ok in all 3 wB97M-V cells |
| r5 `pro6000-pyscf28` (`38201109296`) | `d642f3da` | `e1020c32` | PRO 6000; upstream's `requirements.txt`, then pyscf 2.8.0 and libxc 0.8.1 (cupy 13.4.1, scipy 1.15.3, cutensor 2.2.0) | PASS G1–G8: regression 44 passed + 1 skipped on both trees, 56/56 in 123 s, \|ΔE\| ≤ 5.0e-12 Ha, cycles identical |
| r5 `v100-ci` (`38200149447`) | `d642f3da` | `e1020c32` | Tesla V100-SXM2-16GB (sm_70, `70-real`); upstream's `requirements.txt`, then libxc 0.9.0 (pyscf 2.14.0, cupy 13.4.1, cutensor 2.2.0) | PASS G1–G7; G8 skipped by profile, no verdict. Regression 44 passed + 1 skipped on both trees; 56/56 new tests in 136 s |
| **r6 `pro6000-lock`** (`38333841493`) | **`cb1a2d78`** | **`38df3b74`** | PRO 6000; the lock (pyscf 2.14.0, cupy 14.1.1, libxc 0.8.1, no cutensor) | **PASS G1–G8**: regression 44 passed + 1 skipped on both trees, 56/56 in 123 s, \|ΔE\| ≤ 5.9e-12 Ha, cycles identical, VV10 certificate ok in all 3 wB97M-V cells |
| **r6 `pro6000-pyscf28`** (`38336271676`) | **`cb1a2d78`** | **`38df3b74`** | PRO 6000; upstream's `requirements.txt`, then pyscf 2.8.0 and libxc 0.8.1 (cupy 13.4.1, scipy 1.15.3, cutensor 2.2.0) | **PASS G1–G8**: regression 44 passed + 1 skipped on both trees, 56/56 in 123 s, \|ΔE\| ≤ 4.1e-12 Ha, cycles identical, VV10 certificate ok ×3 |
| **r6 `v100-ci`** (`38335226746`) | **`cb1a2d78`** | **`38df3b74`** | Tesla V100-SXM2-16GB (sm_70, `70-real`); upstream's `requirements.txt`, then libxc 0.9.0 (pyscf 2.14.0, cupy 13.4.1, cutensor 2.2.0) | **PASS G1–G7**; G8 skipped by profile, no verdict. Regression 44 passed + 1 skipped on both trees; 56/56 new tests in 132 s |
| r7 `pro6000-lock` (`39145384949`) | `2b277559` | `9af748a7` | PRO 6000; the lock | PASS G1–G8: regression 44 passed + 1 skipped on both trees, 56/56 in 134 s, \|ΔE\| ≤ 7.3e-12 Ha |
| r7 `pro6000-pyscf28` (`39151512144`, attempt 2) | `2b277559` | `9af748a7` | PRO 6000; upstream's `requirements.txt`, then pyscf 2.8.0 and libxc 0.8.1 | PASS G1–G8: regression 44 passed + 1 skipped on both trees, 56/56 in 155 s, \|ΔE\| ≤ 3.2e-12 Ha |
| r7 `v100-ci` (`39148544740`) | `2b277559` | `9af748a7` | V100 (sm_70); upstream's `requirements.txt`, then libxc 0.9.0 | PASS G1–G7: regression 44 passed + 1 skipped on both trees, 56/56 in 133 s |
| r8 `pro6000-lock` reading 1 (`49699916822`) | `84b03bf5` | `c878f637` | PRO 6000; the lock | **FAIL G6**, 56 of 57. One test's spy unpacked four positional arguments of `_vv10nlc`, and upstream #1109 now passes five. It is a test defect; every library gate passed. The record is banked as `g4psrc_r8_pro6000-lock_reading1.json` |
| r8 `pro6000-lock` (`49702569025`) | `e868ca78` | `c878f637` | PRO 6000; the lock | PASS G1–G8: regression 53 passed + 2 failed + 1 skipped, **identical on both trees**; 57/57 in 128 s; \|ΔE\| ≤ 6.4e-12 Ha. The two failures are upstream's d3cso tests: the lock's pyscf-dispersion predates d3cso |
| **r9 `pro6000-lock-novv10`** (`49729728785`) | **`e299cf61`** | **`c878f637`** | PRO 6000; the lock | **PASS G1–G6 + G8** (no G7: there is no VV10 component). Regression identical on both trees, as r8; 37/37 in 68 s; trio (r2SCAN, B3LYP) \|ΔE\| ≤ 4.5e-12 Ha, cycles identical |
| **r9 `pro6000-pyscf28-novv10`** (`49735735865`) | **`e299cf61`** | **`c878f637`** | PRO 6000; upstream's `requirements.txt`, then pyscf 2.8.0 and libxc 0.8.1 (cupy 13.4.1, cutensor 2.2.0) | **PASS G1–G6 + G8**: regression 55 passed + 1 skipped on both trees; 37/37 in 62 s; \|ΔE\| ≤ 3.6e-12 Ha |
| **r9 `v100-ci-novv10`** (`49739862331`) | **`e299cf61`** | **`c878f637`** | V100 (sm_70); upstream's `requirements.txt`, then libxc 0.9.0 (pyscf 2.14.0, cupy 13.4.1, cutensor 2.2.0) | **PASS G1–G6**: regression 55 passed + 1 skipped on both trees; 37/37 in 84 s, the slowest test 11.6 s |
| **r10 `pro6000-lock-novv10`** (`52043577589`) | **`96b7c21c`** | **`b104d7d3`** | PRO 6000; the lock | **PASS G1–G6 + G8**: regression 56 passed + 2 failed + 1 skipped, **identical on both trees** (the same two upstream d3cso tests); 37/37 in 60 s; trio \|ΔE\| ≤ 7.7e-12 Ha, cycles identical |
| **r10 `pro6000-pyscf28-novv10`** (`52047092792`) | **`96b7c21c`** | **`b104d7d3`** | PRO 6000; upstream's `requirements.txt`, then pyscf 2.8.0 and libxc 0.8.1 | **PASS G1–G6 + G8**: regression 58 passed + 1 skipped on both trees; 37/37 in 62 s; \|ΔE\| ≤ 3.2e-12 Ha |
| **r10 `v100-ci-novv10`** (`52045925673`) | **`96b7c21c`** | **`b104d7d3`** | V100 (sm_70); upstream's `requirements.txt`, then libxc 0.9.0 (pyscf 2.14.0, cupy 13.4.1, cutensor 2.2.0) | **PASS G1–G6**: regression 58 passed + 1 skipped on both trees; 37/37 in 89 s, the slowest test 11.75 s |

**r10 validates the series now proposed, `96b7c21c0e67211f5dcf25a67b15091ecce99efa`**, on upstream
master `b104d7d3520331da00bfe66427b4d21a8ddb6f75` (2026-12-24). The branch is
`mixed-precision-xck-on-b104d7d`: r9's three commits rebased. The only conflicts were upstream
#1115's `exx`/`enlc` bookkeeping on the lines of our hooks in `dft/rks.py` and `df/df_jk.py`; both
sides were kept, and no line of ours changed. The C-PCM options on top (`3efd8dc5`) pass upstream's
seven solvent test files, 118/118 on both trees, and their own 17
(`g4psrc_r10_pro6000-cpcm-novv10.json`, run `52044708031`). The harness changed only its
`BASE_SHA`. The speed re-measurement on this base is in `../relevance/`. The records are
`g4psrc_r10_*.json`.

### r9, on `c878f63`

**r9 validated the series as then proposed, `e299cf61396dd826e8f28e12b9f9206d18da99b0`**, on upstream
master `c878f6370b7f6f9118cf18a933133ae17271312c`. The branch is
`mixed-precision-upstream-novv10-on-c878f63`, with three commits: XC + K, the AO cache, and the
docstring + `FEATURES`. It is the r7 series rebased onto `c878f63`, without the VV10 component,
which was withdrawn in favour of upstream #1109 (see `../relevance/`).

The rebase changed these things:
- The convergence gate moved under upstream's new `check_convergence` result.
- The README line moved to upstream's new `FEATURES` file.
- The docstring's A100 sentence was corrected.

The changes in the harness:
- **No G7.** There is no VV10 kernel to identify.
- **G6** is `test_mixed_precision.py` alone, 37 tests.
- **The trio** runs r2SCAN and B3LYP only.
- The pod now copies upstream's CMake-generated `gpu4pyscf/_build_config.py` into the branch tree.
  Without it the branch could not import.

The other runs on this base:
- r8 validated the four-commit series with VV10, `e868ca78`, after a test-only fix to reading 1's
  failure.
- The C-PCM options on top of r9's series (`42fcc013`) pass upstream's seven solvent test files,
  117/117 on both trees, and their own 17 (`g4psrc_r9_pro6000-cpcm-novv10.json`, run
  `49732002992`).

The records are `g4psrc_r7_*.json`, `g4psrc_r8_*.json` and `g4psrc_r9_*.json`. The G10 relevance
measurement, run `49718282156` on `e868ca78`, is in `../relevance/`.

**r6 validated the then head of the branch, `cb1a2d7817422a9136c502dab9419f4c1ead10b2`**, on
upstream master `38df3b74dc67658e79e3e442cf95f177ab00f2bf`. It is r5's four commits rebased, with no
conflicts, onto `38df3b7`, one upstream commit past `e1020c3`: #950 ("Actual SAD guess"), which
edits `scf/hf.py`, a file the branch also edits (the branch's hunks, in `scf()` and `_kernel`, are
textually independent of it). The branch's own added and removed lines are identical to
`d642f3da`'s, so the diff is still +3054/−39 over ten files with 56 new tests. Upstream's
`requirements.txt` and `unittest.yml` pins are unchanged, so the profiles are r5's. The split
commits are `85a7395` (XC + K), `1348d50` (VV10), `124ee0b` (AO cache) and `cb1a2d7` (docstring and
README).

r5 validated `d642f3da` on upstream master `e1020c32` (runs `38198811227`, `38201109296` and
`38200149447`); its rows above are kept as history. In r5 the base moved from `c1a6e371` by five
upstream commits, none touching the branch's files; one of them, #960, makes upstream's
`test_nr_coach` skip on a pyscf older than 2.15 or a libxc without `COACH`. The code changed since
r4 by the independent review: the four new files carry `# Copyright 2026`; `mf.newton()` with a
policy set refuses (`NotImplementedError`, in `scf/soscf.py`, so the diff now touches ten files);
`k=True` on a functional without exact exchange refuses (it was a silent no-op);
`mf.mixed_precision_record` defaults to `None`; with `xc` and `k` both on, K is held at FP64
whenever XC falls back to FP64; and six new tests cover these, so the new tests number 56 (38 in
`test_mixed_precision.py`, 18 in `test_mixed_precision_vv10.py`). Its split commits were `9b129af`
(XC + K), `301cfe9` (VV10), `5e81866` (AO cache) and `d642f3d` (docstring and README).

The superseded run `38194143624` validated `3d9de5d7` on the same base before the review fixes
(G1–G8 PASS, 50/50, \|ΔE\| ≤ 7.7e-12 Ha); it is recorded here only as superseded and its JSON is
not banked. r4 validated `4d2f3de4` on `c1a6e371`; its change since r3 was tests only
(`@unittest.skipIf(num_devices > 1, ...)` on the test classes that run an SCF with a policy, and a
`MultiGPU` test that patches the device count and asserts the refusal). The earlier heads are kept
on the fork as `mixed-precision-upstream-on-e1020c3` (r5, `d642f3da`),
`mixed-precision-upstream-on-e1020c3-prereview` (`3d9de5d`),
`mixed-precision-upstream-on-c1a6e37-r4` (r4, `4d2f3de`), `mixed-precision-upstream-on-c1a6e37`
(r3, `ac4c668e`), `-on-82bc702` (r2) and `-on-eef5f5b` (r1). The r4 `v100-ci` run was the one
infrastructure re-run of `38023715438`, which found no V100 capacity and created no pod. The
records are `g4psrc_r2.json`, `g4psrc_r3.json`, the three `g4psrc_r4_*.json`, the three
`g4psrc_r5_*.json` and the three `g4psrc_r6_*.json` (`pro6000-lock`, `pro6000-pyscf28`, `v100-ci`): the pod's JSON, with the build
log tail dropped and the run id and status added.

**Why three profiles.** Upstream's `unittest.yml` runs its single-GPU job on a V100 with libxc
0.9.0 and its multi-GPU job on two T4s with pyscf 2.8; r1–r3 ran neither card nor package set. A
profile names the card and the packages installed after the lock, and the gate set: `v100-ci`
omits G8 because its bands and walls are banked on the PRO 6000 and the trio's tier-L estimate does
not fit a 16 GB card beside another tenant.

## Gates

The gate definitions are unchanged since r3, apart from what follows. r6 and r7 changed only the harness's `BASE_SHA`. r8 added upstream's `test_vv10.py` to G5. r9's `-novv10` profiles drop G7 and run the trio without wB97M-V, as described above. The r4 and r5
values per profile are in the runs table above and in the `g4psrc_r4_*.json` and `g4psrc_r5_*.json`
records.

| gate | definition | r6 `pro6000-lock` | r6 `pro6000-pyscf28` | r6 `v100-ci` |
|---|---|---|---|---|
| G1 commits | HEAD is the named SHA; the base is an ancestor | `cb1a2d78` on `38df3b74` | same | same |
| G2 scope | the branch changes only `.py` files under `gpu4pyscf/` plus `README.md`; no compiled input differs | 9 files under `gpu4pyscf/` (`scf/soscf.py` new in r5) plus `README.md` | same | same |
| G3 build | rc 0, 12 libraries, branch copies byte-identical | 12 libraries, 88 s | 12 libraries, 138 s | 12 libraries for `70-real`, 308 s |
| G4 provenance | the wheel was removed; each tree imported itself; libxc came from its wheel; the installed versions equal the profile's | same | same | same |
| G5 regression | upstream `test_df_rks`, `test_df_jk`, `test_rks`, `test_scf`: no test that passed on master failed or skipped on the branch | 44 passed + 1 skipped / same | 44 passed + 1 skipped / same | 44 passed + 1 skipped / same |
| G6 new tests | `test_mixed_precision.py` and `test_mixed_precision_vv10.py`, every test passes, no skips | 38 + 18: 56/56, 123 s | 56/56, 123 s | 56/56, 132 s |
| G7 VV10 identity | the FP32 and df64 launchers are bitwise identical to the NumPy emulation | bitwise | bitwise | bitwise, on sm_70 |
| G8 trio | paracetamol, propranolol and celecoxib × r2SCAN, B3LYP, wB97M-V: \|ΔE\| ≤ 1e-8 Ha, cycles ±1, an FP64 tail, real FP32 use; VV10 certificate in band | \|ΔE\| ≤ 5.9e-12 Ha, cycles identical, certificate ok ×3 | \|ΔE\| ≤ 4.1e-12 Ha, cycles identical, certificate ok ×3 | not run (skipped by profile) |

**Disclosed, not gated (r6).**
- **#950 changes nothing the gates read.** The results match r5's: the same counts on every
  profile, the same trio cycle counts, and \|ΔE\| in the same 1e-12 range. Where #950 changed the
  initial guess, both trees and both sides of the trio start from it.
- **COACH stays skipped.** The V100 profile again reads 44 passed + 1 skipped on both trees.
- **V100 durations, new tests only** (`pytest --durations=20`, in `g4psrc_r6_v100-ci.json`): 132 s
  in all. The slowest single test is 18.5 s (`test_vv10_paracetamol`), then 16.8 s
  (`test_kernels_against_stock_vv10nlc`), 10.8 s and 9.2 s; everything else is under 8 s. One
  RunPod V100, serially, not upstream's runner with `-n 4`.
- **The contraction engine** read `cupy` under the lock and `None` under both `requirements.txt`
  pin sets, on both trees, as in r4 and r5. Recorded only.

**Disclosed, not gated (r5; kept as the record of that run).**
- **The COACH failure is gone.** On the V100 profile (libxc 0.9.0) r5 reads 44 passed + 1 skipped
  on both trees, where r4 read 44 passed + 1 failed: upstream #960, on the new base `e1020c3`,
  makes `test_nr_coach` skip there. The pod's summary counts do not name the skipped test.
- **V100 durations, new tests only** (`pytest --durations=20`, in `g4psrc_r5_v100-ci.json`): 136 s
  in all. The slowest single test is 18.4 s (`test_vv10_paracetamol`), then 16.9 s
  (`test_kernels_against_stock_vv10nlc`), 10.9 s and 9.4 s; everything else is under 9 s. One
  RunPod V100, serially, not upstream's runner with `-n 4`.
- **The contraction engine** read `cupy` under the lock and `None` under both `requirements.txt`
  pin sets, on both trees, as in r4. Recorded only.

**Disclosed, not gated (r4; kept as the record of that run).**
- **The V100 regression failure is upstream's.** `dft/tests/test_rks.py::KnownValues::test_nr_coach`
  fails on master and on the branch alike with `KeyError: "LibXCFunctional: name 'COACH' not
  found."`: the libxc 0.9.0 wheel that upstream's V100 job installs does not name the functional
  that upstream #938 added. G5 records base failures and does not gate them; on this pin set no
  test is skipped, which is why the base's skip count is 0 rather than 1. Upstream has since
  addressed it: #960 (on master at `e1020c3`) makes `test_nr_coach` skip on a pyscf older than
  2.15 or a libxc without `COACH`, so this base failure will not recur on a rebase past it.
- **V100 durations, new tests only** (`pytest --durations=20`, in the JSON): 133 s in all. The
  slowest single test is 18.3 s (`test_vv10_paracetamol`), then 17.5 s
  (`test_kernels_against_stock_vv10nlc`), 11.8 s and 10.0 s; everything else is under 10 s. One
  RunPod V100, serially, not upstream's runner with `-n 4`.
- **The contraction engine** read `cupy` under the lock and `None` under both `requirements.txt`
  pin sets, on both trees. Recorded only.

**Not covered (r4–r6):** multi-GPU (no T4 or multi-GPU pod was rented; the `skipIf(num_devices > 1)`
decorators never fire on one card, and the skip path is exercised only by the patched refusal
test), scipy 1.17 (it declares `requires_python >= 3.11` and the image ships 3.10; r4 Amendment 1
kept the lock's 1.15.3, and r5 and r6 kept it), upstream's full test suite, other architectures than sm_120 and sm_70,
and speed. The walls in the JSON are one run each and are not speed readings.
