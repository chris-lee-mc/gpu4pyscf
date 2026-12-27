#!/usr/bin/env python3
"""G10 of the g4psrc pod (profile `pro6000-relbench`): the pre-registered relevance measurement of
docs/upstream/PREREG-rebase-relevance-1.md, on the fork's branch tree BUILT FROM SOURCE on upstream
master c878f63, which added its own mixed-precision VV10 kernel (pyscf/gpu4pyscf#1109).

Two questions, one pod:
  Q1. Does the opt-in FP32 XC / DF-K mode still pay on the new base? (r2SCAN, B3LYP: M vs S)
  Q2. Is our VV10 component still worth proposing next to upstream's emulated kernel?
      (wB97M-V: Mv, our VV10 alone, vs U, upstream's FFLOAT_CONSERVATIVE mode)

Two halves in one file, as g4psrc_pcmbench.py:

* The plan and the judge are PURE (stdlib only): `CELLS`, `ARM_SPEC`, `judge_cell`,
  `cell_readings`, `summary`. The pod (`g4psrc_pod.py`) and the host tests import them; every gate is
  shown able to FAIL with fake records.
* `--cell <json>` runs one cell on the GPU, in its own process, and streams one `G4PSRC_RELB {json}`
  line per run as it lands, then one `G4PSRC_RELB_CELLEND {json}`. It never judges.

Per cell, three pairs (0 cold, disclosed only; 1 and 2 warm). Within a pair the arms run in the
cell's order: every non-stock arm first, stock last (the bias against every claim). Every run is a
fresh molecule and a fresh `rks.RKS(...).density_fit(...)` at the campaign settings, its SCF timed
between two device synchronisations. No gradient.

Which VV10 pair-sum kernel ran is OBSERVED, never inferred from the arm label: the two upstream
entry points (`VXC_vv10nlc_fock_eval_UWE`, `VXC_vv10nlc_fock_eval_UWE_emulated`) are wrapped with
call counters for the duration of each run.
"""
from __future__ import annotations

import json
import math
import numbers
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
GEOM = os.path.join(REPO, "src", "scf_headtohead", "geometries")

# --------------------------------------------------------------------------------------------- #
# the plan (PREREG-rebase-relevance-1; fixed before dispatch)
# --------------------------------------------------------------------------------------------- #
TRIO = ("paracetamol", "propranolol", "celecoxib")
XCS = ("r2scan", "b3lyp", "wb97m-v")
VV10_XC = "wb97m-v"
# arm -> (family, policy kwargs or None, upstream VV10 emulation mode name)
ARM_SPEC = {
    "M": ("mixed", "best", "FULL_DOUBLE"),        # our best policy for the functional (as the trio)
    "Mv": ("mixed", "vv10_only", "FULL_DOUBLE"),  # wB97M-V: our VV10 component alone, no AO cache
    "U": ("stock", None, "FFLOAT_CONSERVATIVE"),  # wB97M-V: upstream #1109's emulated VV10 kernel
    "S": ("stock", None, "FULL_DOUBLE"),
}
POLICY = {
    "r2scan": {"best": {"xc": True, "ao_cache_fp64": True}},
    "b3lyp": {"best": {"xc": True, "k": True, "xc_switch_tol": 3e-4, "k_switch_tol": 1e-3,
                       "ao_cache_fp64": True}},
    "wb97m-v": {"best": {"vv10": True, "ao_cache_fp64": True}, "vv10_only": {"vv10": True}},
}
ARMS = {"r2scan": ("M", "S"), "b3lyp": ("M", "S"), "wb97m-v": ("M", "Mv", "U", "S")}
PAIRS = (0, 1, 2)
WARM = (1, 2)


def cells_for(xcs=XCS):
    """The cells for a functional set, in XCS order. r10 (PORT-PLAN-upstream-source-build.md,
    "Re-validation r10") measures r2SCAN and B3LYP only: the series has no VV10 component, and the
    wB97M-V arms need our withdrawn VV10 policy."""
    bad = [x for x in xcs if x not in XCS]
    if bad or not xcs:
        raise ValueError(f"unknown or empty functional set {xcs!r}")
    return tuple({"mol": m, "xc": x, "arms": list(ARMS[x])} for x in XCS if x in xcs for m in TRIO)


CELLS = cells_for(XCS)
BASIS, AUXBASIS = "def2-mtzvpp", "def2-tzvpp-jkfit"
GRID_LEVEL, CONV_TOL, MAX_CYCLE = 3, 1e-9, 60
# Gates.
E_TOL = 1e-8                  # |E_arm - E_S|, same pair (Ha)
CYCLE_TOL = {"M": 1, "Mv": 1, "U": 2}   # U: upstream's own test_vv10.py allows 2
VV10_CERT_REL, VV10_CERT_DENLC = 1e-10, 1e-11
# Per-cell subprocess caps (s); their sum is below the pod's G10 cap (RELB_TIMEOUT_S).
CELL_TIMEOUT_S = {("paracetamol", "r2scan"): 250, ("propranolol", "r2scan"): 250,
                  ("celecoxib", "r2scan"): 250, ("paracetamol", "b3lyp"): 250,
                  ("propranolol", "b3lyp"): 250, ("celecoxib", "b3lyp"): 250,
                  ("paracetamol", "wb97m-v"): 450, ("propranolol", "wb97m-v"): 1000,
                  ("celecoxib", "wb97m-v"): 1400}
# Decision rules (read on warm medians, SCF walls, geometric mean over the trio).
D1_RELEVANT = 1.25            # Q1: S/M >= this for r2SCAN AND B3LYP -> STILL RELEVANT
D1_MARGINAL = 1.10            #     below D1_RELEVANT but >= this -> MARGINAL; below -> NOT RELEVANT
D2_KEEP = 1.10                # Q2: U/Mv >= this -> RETAIN AS A QUESTION; below -> WITHDRAW
# Predictions (disclosed, never gated).
PRED_S_OVER_M = {"r2scan": (1.40, 1.90), "b3lyp": (1.40, 2.00)}
PRED_S_OVER_U = (1.5, 3.5)
PRED_U_OVER_MV = (0.7, 1.3)


def runs_of(cell):
    """[(pair, arm)] in run order."""
    return [(p, a) for p in PAIRS for a in cell["arms"]]


def cell_key(cell):
    return f"{cell['mol']}/{cell['xc']}"


def policy_kwargs(xc, arm):
    """The MixedPrecision kwargs of a mixed arm, or None."""
    family, which, _ = ARM_SPEC[arm]
    return None if family == "stock" else dict(POLICY[xc][which])


# --------------------------------------------------------------------------------------------- #
# the judge (pure)
# --------------------------------------------------------------------------------------------- #

def _count(x):
    return isinstance(x, numbers.Integral) and not isinstance(x, bool)


def _real(x):
    return isinstance(x, numbers.Real) and not isinstance(x, bool) and math.isfinite(x)


def _pos(x):
    return _real(x) and x > 0


def run_problems(tag, cell, r):
    """Every gate on one run's own record. Fail closed: a missing key or a wrong type is a problem."""
    probs = []
    try:
        arm = r["arm"]
        family, _, mode = ARM_SPEC[arm]
        if r["converged"] is not True:
            probs.append(f"{tag}: not converged")
        if not _pos(r["wall_s"]):
            probs.append(f"{tag}: wall_s {r['wall_s']!r} not a positive finite time")
        if not (_count(r["cycles"]) and r["cycles"] > 0):
            probs.append(f"{tag}: cycles {r['cycles']!r}")
        st = r["settings"]
        if not (st["grid_level"] == GRID_LEVEL and st["prune_none"] is True
                and st["conv_tol"] == CONV_TOL and st["max_cycle"] == MAX_CYCLE
                and str(st["basis"]).lower() == BASIS and str(st["auxbasis"]).lower() == AUXBASIS
                and str(st["xc"]).lower() == cell["xc"]):
            probs.append(f"{tag}: settings read back {st!r}"[:300])
        # the VV10 kernel that ran: observed through the call counters
        if r["vv10_mode"] != mode:
            probs.append(f"{tag}: _vv10_emulation_mode {r['vv10_mode']!r} != {mode}")
        nf, ne = r["n_uwe_full"], r["n_uwe_emulated"]
        if not (_count(nf) and _count(ne)):
            probs.append(f"{tag}: VV10 kernel counters not integers ({nf!r}, {ne!r})")
        elif cell["xc"] != VV10_XC:
            if nf or ne:
                probs.append(f"{tag}: a VV10 kernel ran on a functional without VV10 ({nf}, {ne})")
        elif arm == "U":
            if not (ne >= r["cycles"] and nf == 0):
                probs.append(f"{tag}: emulated kernel ran {ne}x, FP64 kernel {nf}x "
                             f"({r['cycles']} cycles): not upstream's mode throughout")
        elif arm == "S":
            if not (nf >= r["cycles"] and ne == 0):
                probs.append(f"{tag}: FP64 kernel ran {nf}x, emulated {ne}x ({r['cycles']} cycles)")
        else:   # M, Mv: our pair sum; the stock FP64 kernel exactly once, for the certificate
            if not (ne == 0 and nf == 1):
                probs.append(f"{tag}: emulated {ne}x, FP64 {nf}x: not our VV10 pair sum")
        # the policy: observed off the built object
        rec = r.get("rec")
        if family == "stock":
            if r["mp_none"] is not True or rec is not None:
                probs.append(f"{tag}: the stock run carried a policy or a record")
        elif not isinstance(rec, dict):
            probs.append(f"{tag}: no mixed_precision_record")
        else:
            if rec["policy"] != r["policy_expected"]:
                probs.append(f"{tag}: recorded policy {rec['policy']!r} != {r['policy_expected']!r}")
            if rec["fp64_tail"] is not True:
                probs.append(f"{tag}: no FP64 tail")
            if cell["xc"] == VV10_XC:
                calls = list(rec["vv10"])
                if not ("fp32" in calls and calls[-2:] == ["df64", "df64"] and "fp64" not in calls):
                    probs.append(f"{tag}: VV10 calls {calls} (want FP32 then a df64 tail)")
                cert = rec["vv10_cert"]
                if not (isinstance(cert, dict) and cert.get("ok") is True
                        and all(_real(v) and v <= VV10_CERT_REL for v in cert["rel"].values())
                        and _real(cert["denlc"]) and cert["denlc"] <= VV10_CERT_DENLC):
                    probs.append(f"{tag}: VV10 certificate not ok: {cert!r}"[:300])
            else:
                if not (_count(rec["n_xc_fp32"]) and rec["n_xc_fp32"] >= 1):
                    probs.append(f"{tag}: no FP32 XC call")
                if cell["xc"] == "b3lyp" and not (_count(rec["n_k_fp32"]) and rec["n_k_fp32"] >= 1
                                                  and rec["k_full_rebuild_call"] is not None):
                    probs.append(f"{tag}: FP32 K not exercised")
            want_tier = None
            if policy_kwargs(cell["xc"], arm).get("ao_cache_fp64"):
                want_tier = "fp64" if cell["xc"] == VV10_XC else "fp64+fp32"
            if rec["ao_cache_tier"] != want_tier:
                probs.append(f"{tag}: AO cache tier {rec['ao_cache_tier']!r} != {want_tier!r}")
    except Exception as e:
        probs.append(f"{tag}: malformed record: {type(e).__name__}: {e}"[:300])
    return probs


def judge_cell(cell, runs, end):
    """(problems, readings). `end` is the cell's CELLEND record or None (cap or crash). Never raises.
    Readings are disclosed only."""
    key = cell_key(cell)
    if end is None:
        return [f"{key}: never finished (cap or crash)"], {}
    if end.get("error"):
        return [f"{key}: {end['error']}"], {}
    order = [(r.get("pair"), r.get("arm")) for r in runs]
    if order != runs_of(cell):
        return [f"{key}: runs {order}, expected {runs_of(cell)}"], {}
    errs = [f"{key} p{r['pair']} {r['arm']}: {r['error']}" for r in runs if r.get("error")]
    if errs:
        return errs, {}
    probs = []
    for r in runs:
        probs += run_problems(f"{key} p{r['pair']} {r['arm']}", cell, r)
    by = {(r["pair"], r["arm"]): r for r in runs}
    try:
        for f in ("ngrids", "naux", "nao"):
            vals = {repr(r["settings"][f]) for r in runs}
            if len(vals) != 1:
                probs.append(f"{key}: {f} differs across runs {sorted(vals)}")
    except Exception as e:
        probs.append(f"{key}: settings unreadable: {type(e).__name__}: {e}"[:300])
    for p in PAIRS:
        s = by[(p, "S")]
        for a in cell["arms"]:
            if a == "S":
                continue
            m, tag = by[(p, a)], f"{key} p{p} {a} vs S"
            try:
                de = abs(float(m["e"]) - float(s["e"]))
                if not de <= E_TOL:
                    probs.append(f"{tag}: |dE| {de:.3e} > {E_TOL:g}")
                if not (_count(m["cycles"]) and _count(s["cycles"])
                        and abs(m["cycles"] - s["cycles"]) <= CYCLE_TOL[a]):
                    probs.append(f"{tag}: cycles {s['cycles']!r} vs {m['cycles']!r}")
            except Exception as e:
                probs.append(f"{tag}: malformed: {type(e).__name__}: {e}"[:300])
    return probs, cell_readings(cell, by)


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def _geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def cell_readings(cell, by):
    """Warm medians of every arm's SCF wall, and the ratios. Disclosed only."""
    out = {}
    try:
        w = {a: _median([float(by[(p, a)]["wall_s"]) for p in WARM]) for a in cell["arms"]}
        out["scf_s"] = w
        sp = {}
        for num, den in (("S", "M"), ("S", "Mv"), ("S", "U"), ("U", "Mv"), ("U", "M")):
            if num in w and den in w:
                sp[f"{num}/{den}"] = w[num] / w[den]
        out["ratio"] = sp
        out["cold_s"] = {a: float(by[(0, a)]["wall_s"]) for a in cell["arms"]}
        out["cycles"] = {f"p{p} {a}": by[(p, a)]["cycles"] for p in PAIRS for a in cell["arms"]}
        out["dE_vs_S"] = {a: max(abs(float(by[(p, a)]["e"]) - float(by[(p, "S")]["e"]))
                                 for p in PAIRS) for a in cell["arms"] if a != "S"}
        out["nao"] = by[(1, "S")]["settings"]["nao"]
        out["vv10_kernel_calls"] = {a: [by[(1, a)]["n_uwe_full"], by[(1, a)]["n_uwe_emulated"]]
                                    for a in cell["arms"]}
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    return out


def summary(cells, xcs=XCS):
    """The two decisions and the predictions over [{key, problems, readings}]. A decision is
    UNDECIDED unless every cell it reads is present with no problem. D2 is NOT MEASURED when the
    functional set has no VV10 functional (r10), never UNDECIDED-read-as-anything."""
    ok = {c["key"]: c for c in cells if not c["problems"]}
    out = {"D1": "UNDECIDED", "D2": "UNDECIDED" if VV10_XC in xcs else "NOT MEASURED",
           "geomean": {}, "predictions": {}}

    def gm(xc, ratio):
        keys = [f"{m}/{xc}" for m in TRIO]
        if not all(k in ok for k in keys):
            return None
        try:
            return _geomean([ok[k]["readings"]["ratio"][ratio] for k in keys])
        except Exception:
            return None

    s_m = {xc: gm(xc, "S/M") for xc in XCS if xc in xcs}
    out["geomean"] = {f"{xc} S/M": v for xc, v in s_m.items()}
    s_u = u_mv = None
    if VV10_XC in xcs:
        out["geomean"]["wb97m-v S/Mv"] = gm(VV10_XC, "S/Mv")
        out["geomean"]["wb97m-v S/U"] = s_u = gm(VV10_XC, "S/U")
        out["geomean"]["wb97m-v U/Mv"] = u_mv = gm(VV10_XC, "U/Mv")
        out["geomean"]["wb97m-v U/M"] = gm(VV10_XC, "U/M")
    if s_m.get("r2scan") is not None and s_m.get("b3lyp") is not None:
        low = min(s_m["r2scan"], s_m["b3lyp"])
        out["D1"] = ("STILL RELEVANT" if low >= D1_RELEVANT else
                     "MARGINAL" if low >= D1_MARGINAL else "NOT RELEVANT")
    if u_mv is not None:
        out["D2"] = "RETAIN AS A QUESTION" if u_mv >= D2_KEEP else "WITHDRAW"
    for xc, (lo, hi) in PRED_S_OVER_M.items():
        if s_m.get(xc) is not None:
            out["predictions"][f"{xc} S/M in {(lo, hi)}"] = lo <= s_m[xc] <= hi
    if s_u is not None:
        out["predictions"][f"wb97m-v S/U in {PRED_S_OVER_U}"] = (
            PRED_S_OVER_U[0] <= s_u <= PRED_S_OVER_U[1])
    if u_mv is not None:
        out["predictions"][f"wb97m-v U/Mv in {PRED_U_OVER_MV}"] = (
            PRED_U_OVER_MV[0] <= u_mv <= PRED_U_OVER_MV[1])
    out["model_miss"] = sorted(k for k, v in out["predictions"].items() if v is False)
    return out


# --------------------------------------------------------------------------------------------- #
# the GPU half
# --------------------------------------------------------------------------------------------- #

def emit(tag, obj):
    print(f"{tag} " + json.dumps(obj, default=str, separators=(",", ":")), flush=True)


def read_xyz(name):
    with open(os.path.join(GEOM, f"{name}.xyz")) as f:
        lines = f.read().splitlines()
    n = int(lines[0].split()[0])
    return "\n".join(" ".join(ln.split()[:4]) for ln in lines[2:2 + n])


def _sync():
    import cupy
    cupy.cuda.runtime.deviceSynchronize()


class KernelCounter:
    """Counts calls to upstream's two VV10 pair-sum entry points for the duration of a run, by
    wrapping them on numint.libgdft. Restores the originals on exit, whatever happens."""
    NAMES = {"full": "VXC_vv10nlc_fock_eval_UWE", "emulated": "VXC_vv10nlc_fock_eval_UWE_emulated"}

    def __init__(self, lib):
        self.lib, self.n, self._orig = lib, {k: 0 for k in self.NAMES}, {}

    def __enter__(self):
        for key, name in self.NAMES.items():
            fn = getattr(self.lib, name)
            self._orig[name] = fn

            def wrapped(*args, _fn=fn, _key=key):
                self.n[_key] += 1
                return _fn(*args)
            setattr(self.lib, name, wrapped)
        return self

    def __exit__(self, *exc):
        for name, fn in self._orig.items():
            setattr(self.lib, name, fn)
        return False


def _vv10_mode_of(mf):
    """The VV10 kernel mode the SCF object selects, read back off the object: the c878f63
    attribute, or on a base with #1117 the NumInt's mixed_precision switch (which nr_nlc_vxc maps to
    FFLOAT_CONSERVATIVE on CUDA, else FULL_DOUBLE). Never the arm label."""
    if hasattr(mf, "_vv10_emulation_mode"):
        return getattr(mf._vv10_emulation_mode, "name", None)
    flag = getattr(mf._numint, "mixed_precision", None)
    if not isinstance(flag, bool):
        return None
    return "FFLOAT_CONSERVATIVE" if flag else "FULL_DOUBLE"


def one_run(atom, cell, arm):
    import pyscf
    from gpu4pyscf.dft import rks, numint
    from gpu4pyscf.dft.mixed_precision import MixedPrecision
    _, _, mode = ARM_SPEC[arm]
    kw = policy_kwargs(cell["xc"], arm)
    mol = pyscf.M(atom=atom, basis=BASIS, verbose=0)
    mf = rks.RKS(mol, xc=cell["xc"])
    mf.grids.level = GRID_LEVEL
    mf.grids.prune = None
    mf = mf.density_fit(auxbasis=AUXBASIS)
    mf.conv_tol = CONV_TOL
    mf.max_cycle = MAX_CYCLE
    if hasattr(mf, "_vv10_emulation_mode"):
        # base c878f63: upstream #1109's per-SCF attribute
        mf._vv10_emulation_mode = numint.VV10EmulationMode[mode]
    else:
        # base >= dc5d030 (#1117): the attribute is gone; upstream's global mixed_precision switch,
        # copied onto the NumInt, selects the emulated VV10 kernel. Set it explicitly per arm.
        mf._numint.mixed_precision = (mode == "FFLOAT_CONSERVATIVE")
    policy = None if kw is None else MixedPrecision(**kw)
    mf.mixed_precision = policy
    run = {"arm": arm, "policy_expected": None if policy is None else repr(policy)}
    with KernelCounter(numint.libgdft) as kc:
        _sync()
        t0 = time.perf_counter()
        e = mf.kernel()
        _sync()
        wall = time.perf_counter() - t0
    run.update(wall_s=round(wall, 4), e=float(e), cycles=int(mf.cycles),
               converged=bool(mf.converged), mp_none=mf.mixed_precision is None,
               vv10_mode=_vv10_mode_of(mf),
               n_uwe_full=kc.n["full"], n_uwe_emulated=kc.n["emulated"])
    wdf = mf.with_df
    run["settings"] = {"grid_level": mf.grids.level, "prune_none": mf.grids.prune is None,
                       "ngrids": int(mf.grids.coords.shape[0]), "conv_tol": mf.conv_tol,
                       "max_cycle": mf.max_cycle, "basis": mol.basis, "auxbasis": wdf.auxbasis,
                       "naux": int(getattr(wdf, "naux", None) or wdf.auxmol.nao),
                       "nao": int(mol.nao), "xc": mf.xc}
    r = getattr(mf, "mixed_precision_record", None)
    run["rec"] = None if r is None else {
        "policy": r["policy"], "fp64_tail": r["fp64_tail"],
        "n_xc_fp32": list(r["xc"]).count("fp32"), "n_k_fp32": list(r["k"]).count("fp32"),
        "k_full_rebuild_call": r.get("k_full_rebuild_call"),
        "ao_cache_tier": r.get("ao_cache_tier"), "vv10": list(r.get("vv10") or []),
        "vv10_cert": r.get("vv10_cert")}
    return run


def run_cell(cell):
    import gc
    atom = read_xyz(cell["mol"])
    for p, arm in runs_of(cell):
        gc.collect()
        try:
            run = one_run(atom, cell, arm)
        except Exception as e:
            run = {"arm": arm, "error": f"{type(e).__name__}: {e}"[:300]}
        run["pair"] = p
        emit("G4PSRC_RELB", {"key": cell_key(cell), "run": run})


def main(argv):
    cell = json.loads(argv[argv.index("--cell") + 1])
    import gpu4pyscf
    print("G4PSRC_RELB_FROM " + os.path.realpath(gpu4pyscf.__file__), flush=True)
    end = {"key": cell_key(cell), "error": None}
    t0 = time.time()
    try:
        run_cell(cell)
    except Exception as e:
        end["error"] = f"{type(e).__name__}: {e}"[:300]
    end["wall_s"] = round(time.time() - t0, 1)
    emit("G4PSRC_RELB_CELLEND", end)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
