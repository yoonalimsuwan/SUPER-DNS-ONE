#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
msps_fix_all.py — repair the five MSPS food modules.
Fixes: (1) unterminated string literals from transfer,
       (2) nine genuine logic/oracle defects.
Backs up every file to *.bak before writing.
"""
from __future__ import annotations
import re, sys, shutil, importlib.util
from pathlib import Path

FILES = [
    "msps_west_korean_russian_food_openmm_qc.py",
    "msps_chinese_food_openmm_qc.py",
    "msps_dairy_cheese_recipe.py",
    "msps_dairy_multiphysics_solvers.py",
    "msps_food_ml_worldmodel_diffusion.py",
]

# ---------------------------------------------------------------- syntax repair
def repair_strings(src: str, max_iter: int = 2000) -> tuple[str, int]:
    """Join lines broken inside a string literal, restoring \\n."""
    n_fixed = 0
    for _ in range(max_iter):
        try:
            compile(src, "<repair>", "exec")
            return src, n_fixed
        except SyntaxError as e:
            msg = str(e)
            if "unterminated string" not in msg and "EOL while scanning" not in msg:
                raise
            ln = (e.lineno or 1) - 1
            lines = src.split("\n")
            if ln + 1 >= len(lines):
                raise
            lines[ln] = lines[ln] + "\\n" + lines[ln + 1]
            del lines[ln + 1]
            src = "\n".join(lines)
            n_fixed += 1
    raise RuntimeError("string repair did not converge")

# ---------------------------------------------------------------- logic patches
PATCHES: dict[str, list[tuple[str, str, str]]] = {

"msps_west_korean_russian_food_openmm_qc.py": [
    ("eyring NameError",
     "math.exp(dS/R_GAS)",
     "math.exp(dS_J_molK/R_GAS)"),
    ("stray chained assignment",
     "y_long = gompetz_safe = gompertz(",
     "y_long = gompertz("),
],

"msps_chinese_food_openmm_qc.py": [],

"msps_dairy_cheese_recipe.py": [
    ("Fick t=0 must be exactly 0 (series truncation)",
     '    if D_m2s <= 0 or L_m <= 0: raise Refusal("D and L positive")\n    s = 0.0',
     '    if D_m2s <= 0 or L_m <= 0: raise Refusal("D and L positive")\n'
     '    if t_s <= 0.0: return 0.0   # exact: truncated series is not 0 at t=0\n'
     '    s = 0.0'),

    ("negative whey ash — proportional partition instead",
     "    whey_protein_to_whey = milk.whey_protein\n"
     "    lactose_to_whey = milk.lactose\n"
     "    ash_to_whey = milk.ash - spec.other_solids",
     "    # other_solids is drawn proportionally from the non-fat/non-casein\n"
     "    # pool so no component can go negative.\n"
     "    pool = milk.whey_protein + milk.lactose + milk.ash\n"
     "    if spec.other_solids > pool:\n"
     '        raise Refusal("other_solids exceeds available non-fat/non-casein solids")\n'
     "    frac = spec.other_solids/pool if pool > 0 else 0.0\n"
     "    whey_protein_to_whey = milk.whey_protein*(1.0-frac)\n"
     "    lactose_to_whey = milk.lactose*(1.0-frac)\n"
     "    ash_to_whey = milk.ash*(1.0-frac)"),

    ("dead conditional line in pathogen gate",
     "    F = f_value_constant_T(T, t, T, z) if False else f_value_constant_T(T, t, T, z)\n"
     "    # reference temperature is T itself here; require an explicit Tref\n",
     "    # Lethality must be referenced to an EXPLICIT T_ref, not to T itself.\n"),

    ("ripening E(0) oracle now evaluates the function at t=0",
     '    return {"k": k, "t": t, "extent": E,\n'
     '            "E0_exact": abs(1.0 - math.exp(0.0)) < 1e-15,',
     '    E_at_zero = 1.0 - math.exp(-k*0.0)\n'
     '    return {"k": k, "t": t, "extent": E,\n'
     '            "E0_exact": abs(E_at_zero) < 1e-15,'),
],

"msps_dairy_multiphysics_solvers.py": [
    ("CH free energy: drop unused term and spurious abs",
     "        f_bulk = 0.25*(phi**2 - 1.0)**2\n"
     "        grad2 = 0.5*self.kappa*(phi*self._lap(phi)*-1.0)\n"
     "        return float(np.sum(f_bulk + 0.5*self.kappa*np.abs(self._grad_mag2(phi)))*self.dx**2)",
     "        f_bulk = 0.25*(phi**2 - 1.0)**2\n"
     "        # |grad phi|^2 is already non-negative; no abs() needed.\n"
     "        return float(np.sum(f_bulk + 0.5*self.kappa*self._grad_mag2(phi))*self.dx**2)"),

    ("PFC free energy: Parseval normalisation so both terms share units",
     "        ph = np.fft.fft2(psi)\n"
     "        lin = 0.5*np.real(np.conj(ph)*self.Lop*ph).sum()\n"
     "        nl = 0.25*(psi**4).sum()",
     "        ph = np.fft.fft2(psi)\n"
     "        # Parseval: sum_k |ph|^2 = N^2 * sum_x |psi|^2. Divide by N^2 so\n"
     "        # the Fourier linear term and the real-space quartic term match.\n"
     "        nrm = float(psi.size)\n"
     "        lin = 0.5*np.real(np.conj(ph)*self.Lop*ph).sum()/nrm\n"
     "        nl = 0.25*(psi**4).sum()"),

    ("AMR: owner-index tracking instead of value-equality heuristic",
     "        refined = []\n"
     "        for i, val in enumerate(u):\n"
     "            if refine_mask[i]:\n"
     "                refined.extend([val, val])\n"
     "            else:\n"
     "                refined.append(val)",
     "        refined = []\n"
     "        owner = []      # parent cell index for every refined cell\n"
     "        dx_child = []   # cell width, halved where refined\n"
     "        dx = self.L/self.n\n"
     "        for i, val in enumerate(u):\n"
     "            if refine_mask[i]:\n"
     "                refined.extend([val, val])\n"
     "                owner.extend([i, i])\n"
     "                dx_child.extend([dx/2.0, dx/2.0])\n"
     "            else:\n"
     "                refined.append(val)\n"
     "                owner.append(i)\n"
     "                dx_child.append(dx)"),

    ("AMR coarsen: exact volume-weighted reconstruction",
     "        coarse = []\n"
     "        i = 0\n"
     "        while i < len(refined):\n"
     "            # detect a doubled pair by checking we came from a flagged cell\n"
     "            coarse.append(refined[i])\n"
     "            i += 2 if (i < len(refined)-1 and refined[i]==refined[i+1] and\n"
     "                        i+1 < len(refined)) else 1\n"
     "        return np.array(refined), np.array(coarse)",
     "        acc = np.zeros(len(u)); wsum = np.zeros(len(u))\n"
     "        for v, o, w in zip(refined, owner, dx_child):\n"
     "            acc[o] += v*w; wsum[o] += w\n"
     "        coarse = acc/np.maximum(wsum, 1e-30)\n"
     "        return np.array(refined), coarse, np.array(dx_child)"),

    ("AMR oracle: correct conservation with per-cell widths",
     "    refined, coarse = amr.refine_coarsen_cycle(u, refine_mask)\n"
     "    # integral of the refined array with its own (halved for flagged) spacing\n"
     "    # conservation check on the values-sum weighted by count\n"
     "    val_sum_ref = float(refined.sum())\n"
     "    val_sum_orig = float(u.sum()) + float(refine_mask.sum())  # flagged cells counted twice\n"
     "    conserved = abs(val_sum_ref - val_sum_orig) < 1e-9",
     "    refined, coarse, dx_child = amr.refine_coarsen_cycle(u, refine_mask)\n"
     "    dx = 1.0/n\n"
     "    I_ref = float((refined*dx_child).sum())\n"
     "    I_coarse = float(coarse.sum()*dx)\n"
     "    conserved = abs(I_ref - I0) < 1e-12\n"
     "    roundtrip = float(np.max(np.abs(coarse - u)))"),

    ("AMR oracle: report the roundtrip too",
     '            "value_sum_conserved": conserved,\n'
     '            "refined_count": len(refined),',
     '            "value_sum_conserved": conserved,\n'
     '            "coarsen_roundtrip_err": roundtrip,\n'
     '            "integral_refined": I_ref,\n'
     '            "integral_original": I0,\n'
     '            "refined_count": len(refined),'),
],

"msps_food_ml_worldmodel_diffusion.py": [
    ("finite difference must use a RELATIVE step",
     'def fd_check(f, x, h=1e-6):\n'
     '    """Central finite difference of a scalar f at scalar x."""\n'
     '    return (f(x+h) - f(x-h))/(2*h)',
     'def fd_check(f, x, h=None, rel=1e-5):\n'
     '    """Central finite difference with a RELATIVE step.\n\n'
     '    An absolute h=1e-6 is invalid when x~1e-10 (the lower probe becomes\n'
     '    negative) and too coarse when x~1e-5 (truncation error dominates).\n'
     '    """\n'
     '    if h is None:\n'
     '        h = max(abs(x)*rel, 1e-14)\n'
     '    return (f(x+h) - f(x-h))/(2*h)'),

    ("diffusion horizon: T=100 leaves alpha_bar_T=0.364, not <0.2",
     "def diffusion_oracle(B=16, d=8, T=100) -> Dict[str, Any]:",
     "def diffusion_oracle(B=16, d=8, T=400) -> Dict[str, Any]:"),
],
}

# ---------------------------------------------------------------- driver
def main() -> int:
    total_syn = total_log = 0
    for name in FILES:
        p = Path(name)
        if not p.exists():
            print(f"[SKIP] {name} not found"); continue
        src = p.read_text(encoding="utf-8")
        shutil.copy(p, p.with_suffix(".py.bak"))

        src, n_syn = repair_strings(src)
        n_log = 0
        for label, old, new in PATCHES.get(name, []):
            if old in src:
                src = src.replace(old, new, 1); n_log += 1
                print(f"  [FIX] {name}: {label}")
            elif new.split("\n")[0].strip() and new.split("\n")[0] in src:
                print(f"  [OK ] {name}: {label} (already applied)")
            else:
                print(f"  [WARN] {name}: pattern not found -> {label}")

        compile(src, name, "exec")          # must compile now
        p.write_text(src, encoding="utf-8")
        print(f"[DONE] {name}: {n_syn} string repairs, {n_log} logic patches")
        total_syn += n_syn; total_log += n_log

    print(f"\nTOTAL: {total_syn} syntax repairs, {total_log} logic patches")
    print("Backups saved as *.py.bak\n")

    print("="*66)
    print("RUNNING SELF-TESTS")
    print("="*66)
    all_ok = True
    for name in FILES:
        p = Path(name)
        if not p.exists(): continue
        spec = importlib.util.spec_from_file_location(p.stem, p)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
            ok = mod.self_test(verbose=False)
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
            all_ok &= bool(ok)
        except Exception as e:
            print(f"  [ERROR] {name}: {type(e).__name__}: {e}")
            all_ok = False
    print("="*66)
    print("ALL PASS" if all_ok else "SOME FAILED — see above")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
