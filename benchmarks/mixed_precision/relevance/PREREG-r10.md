# r10 pre-registration and result, as written

This is the "Re-validation r10" section of the port plan (`docs/upstream/PORT-PLAN-upstream-source-build.md`
in gpu-conformer-engine, commit 9c23e10d), copied verbatim except that one line on commit authorship is shortened. The pre-registration was committed (264a1094)
before the first r10 dispatch; the RESULT was appended as each profile reported.

## Re-validation r10: rebased on upstream master `b104d7d`, beside upstream's global `mixed_precision` switch

**Status 2026-12-27: written before any r10 dispatch.** Changes go only in dated amendments below,
written before the dispatch they govern.

**The new base.** Upstream master `b104d7d3520331da00bfe66427b4d21a8ddb6f75` (2026-12-24) is 17
commits past `c878f63`. Four of them touch what the series touches or measures:
- **#1117 (`dc5d030`), "global mixed-precision configuration".** It adds
  `gpu4pyscf.__config__.mixed_precision = False`, copied onto every `NumInt` as
  `ni.mixed_precision`. Today the switch only selects the emulated VV10 kernel. `mf._vv10_emulation_mode`
  is removed. Our mode refuses NLC functionals, so the two never act on the same SCF. The switch
  does change the API question for the proposal; r10 does not change our API.
- **#1115 (`acd8659`), `exx`/`enlc` in `scf_summary`.** `rks.get_veff` and the RKS branch of
  `df_jk._DFHF.get_veff` now tag `exx` and `enlc` on `vhf`, and `energy_elec` reads them. These are
  the functions our first commit hooks into.
- **`hf.SCF.get_jk` refactor (`_get_vhfopt`).** Direct-SCF only; our DF path does not call it.
- **#1124 (`9945b69`), the Rys quadrature refactor.** It rewrites the `gvhf-rys` int3c2e fill
  kernels, so the stock DF build's own cost may move. That is why G10 is repeated (below).

**What is validated.**
- Fork branch `mixed-precision-xck-on-b104d7d` @ `96b7c21c0e67211f5dcf25a67b15091ecce99efa`
  (tree `7809a4d`). The three commits of `mixed-precision-xck-on-c878f63` (`bf066e6`), rebased.
  - The first commit conflicted in `dft/rks.py` and `df/df_jk.py`. Both conflicts were upstream's
    `exx = enlc = 0` and `tag_array(..., exx=exx, enlc=enlc, ...)` next to our hooks. Both sides
    are kept; no line of ours changed. The other two commits replayed cleanly.
  - `git range-diff` marks commits 2 and 3 `=`, and commit 1 `!` for the context lines only.
- C-PCM branch `mixed-precision-xck-cpcm-on-b104d7d` @ `3efd8dc53ffa0dbabd7e311908f85dd5f6872a29`
  (tree `7a967cf`). The five C-PCM commits replayed without a conflict; `range-diff` marks all five
  `=`. Upstream's only solvent change in the window is #1107 (SMD CDS lookup for ECP atoms).
- Author and committer are unchanged.

**Harness changes.**
- `runpod_g4psrc.BASE_SHA` moves to `b104d7d`.
- New profile `pro6000-relbench-novv10`: G1–G4 + G10, landing as `pro6000-relbench`, with
  `relb_xcs = (r2scan, b3lyp)`. `g4psrc_relbench.cells_for(xcs)` builds its six cells and
  `summary(cells, xcs)` reports D2 as `NOT MEASURED`, never `UNDECIDED`.
- On a base without `mf._vv10_emulation_mode`, a run sets upstream's switch explicitly per arm
  (`False` for `S` and `M`) and reads the VV10 mode back off `mf._numint.mixed_precision`. The
  existing gate (the read-back mode must equal the arm's) and the kernel call counters (no VV10
  kernel may run on r2SCAN or B3LYP) are unchanged.
- Five new host tests. Stash-falsified before dispatch: four fail against the r9 harness. The fifth
  (`test_a_stock_run_with_upstreams_switch_on_fails_the_mode_gate`) passes on both, by design: it
  pins that the *unchanged* mode gate refuses a stock run with upstream's switch left on. Six
  existing profile and base-pin tests also fail against the r9 harness.

**Dispatch, serialised, under r8's rules:**
1. `pro6000-lock-novv10` on `96b7c21`;
2. `pro6000-cpcm-novv10` on `3efd8dc`;
3. `v100-ci-novv10` on `96b7c21`;
4. `pro6000-pyscf28-novv10` on `96b7c21`;
5. `pro6000-relbench-novv10` on `96b7c21`.

As before:
- one infrastructure re-run per profile;
- a capacity miss is not a run;
- a FAIL on G2 or G5–G8 is a finding and is not re-run.
- G10's gates (energy, cycles, settings, kernel counters, policy record) are correctness gates: a
  G10 FAIL is a finding.

**Pass criteria.** Profiles 1–4: as r9. Profile 5: every gate on every run and cell, as
PREREG-rebase-relevance-1. **D1 rule unchanged:** STILL RELEVANT iff the warm-median S/M geometric
mean over the trio is ≥ 1.25 for both r2SCAN and B3LYP; MARGINAL ≥ 1.10; else NOT RELEVANT.

**Predictions (disclosed, never gated).** S/M within ±10% of the c878f63 readings (r2SCAN 1.724,
B3LYP 1.757). A larger move is a finding to explain before any figure is quoted, not a failure.

**What the drafts quote.** If D1 is decided, the PR and RFC notes quote the r10 ratios and keep the
c878f63 ones as history. If D1 is UNDECIDED, they quote the c878f63 ratios, labelled with their base.

### r10 RESULT (2026-12-27; filled in as each profile reports)

All on base `b104d7d`, each library built from source at the card's own arch; `RUN_ID` on line 2
checked against the run for every sentinel.

**`pro6000-lock-novv10`: PASS, G1–G6 + G8 (G7 skipped by profile).**
- Run `52043577589`, `RUN_ID=52043577589-1-264a1094`. Sentinel
  `ci-results/g4psrc-264a10942965-pro6000-lock-novv10.txt`. Fork `96b7c21`, RTX PRO 6000 Blackwell
  Workstation, pyscf 2.14.0, libxc 0.8.1.
- Build 32 s, 12 libraries (upstream added `librys.so`). `_build_config.py` copied.
- G5: base and branch identical, 56 passed, 2 failed, 1 skipped. The 2 failures are the same
  upstream d3cso tests as r8/r9 (`KeyError: 'd3cso'`, the lock's pyscf-dispersion predates it),
  failing on both sides. Upstream added 3 tests to these files since `c878f63`.
- G6: 37/37 in 60 s.
- G8: six cells, |ΔE| ≤ 7.7e-12 Ha, equal cycles in every cell.

**`pro6000-cpcm-novv10`: PASS, G1–G6.**
- Run `52044708031`, `RUN_ID=52044708031-1-264a1094`. Sentinel
  `ci-results/g4psrc-264a10942965-pro6000-cpcm-novv10.txt`. Fork `3efd8dc`.
- G5: upstream's seven solvent test files, 118/118 on the base and 118/118 on the branch (one more
  than r9: #1107's SMD test).
- G6: `test_pcm_cpcm_opt.py`, 17/17.

**`v100-ci-novv10`: PASS, G1–G6.**
- Run `52045925673`, `RUN_ID=52045925673-1-f264d4ad` (engine HEAD moved by a docs-only commit
  between dispatches; the harness files are identical). Sentinel
  `ci-results/g4psrc-f264d4adabaf-v100-ci-novv10.txt`. Tesla V100-SXM2-16GB (sm_70), upstream's
  pins: pyscf 2.14.0, libxc 0.9.0, cupy 13.4.1, cuTENSOR 2.2.0.
- G5: 58 passed and 1 skipped on both trees.
- G6: 37/37 in 89 s; the slowest test 11.75 s, so none needs the `slow` mark.

**`pro6000-pyscf28-novv10`: PASS, G1–G6 + G8.**
- Run `52047092792`, `RUN_ID=52047092792-1-f264d4ad`. Sentinel
  `ci-results/g4psrc-f264d4adabaf-pro6000-pyscf28-novv10.txt`. pyscf 2.8.0, libxc 0.8.1.
- G5: 58 passed and 1 skipped on both trees.
- G6: 37/37.
- G8: six cells, |ΔE| ≤ 3.2e-12 Ha, equal cycles.

**`pro6000-relbench-novv10`: PASS, G1–G4 + G10. D1 = STILL RELEVANT; D2 NOT MEASURED (by design).**
- Run `52048478425`, `RUN_ID=52048478425-1-f264d4ad`. Sentinel
  `ci-results/g4psrc-f264d4adabaf-pro6000-relbench-novv10.txt`. Fork `96b7c21`, RTX PRO 6000
  Blackwell Workstation, idle board power 80.6 W (uncontended).
- Every gate on all 36 runs and six cells held: all converged, |ΔE| vs stock ≤ 7.7e-12 Ha in the
  same pair, cycles identical across arms in every pair, settings read back as planned. The VV10
  mode read back off `mf._numint.mixed_precision` was `FULL_DOUBLE` on every run, and no VV10
  kernel ran (counters 0/0).
- Warm-median stock wall ÷ mixed wall:

| | paracetamol | propranolol | celecoxib | geomean | on `c878f63` |
|---|---|---|---|---|---|
| r2SCAN | 1.771 | 1.660 | 1.745 | **1.725** | 1.724 |
| B3LYP | 1.713 | 1.754 | 1.838 | **1.767** | 1.757 |

- Both predictions held: within ±10% of the `c878f63` readings (+0.0% and +0.6%), and inside the
  original bands. Against the `c878f63` CSV, every warm-median wall rose by +0.4% to +2.7% (stock
  +0.5% to +2.7%, mixed +0.4% to +1.8%; celecoxib r2SCAN stock 14.911 → 15.080 s), on a different
  pod: #1124's Rys refactor did not move the DF-RKS SCF measurably on this card.

No infrastructure re-run and no capacity miss in r10.

### r10 closes (2026-12-27): all five profiles PASS

The three-commit series `96b7c21` and the C-PCM series `3efd8dc` on `b104d7d` are validated, and
the D1 speed reading is current on this base. The PR and RFC notes quote the r10 ratios.
