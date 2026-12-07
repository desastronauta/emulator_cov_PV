"""
Step 1. Run CLASS at each point of a Sobol design in (Omega_m, Omega_b, h) and save
the two curves I0(r), I2(r) (small .npz files, no pickling problems).

Parallel use (SLURM array): task T of N handles the design points i with i % N == T. Tasks never touch the
same file, and re-running is safe: finished points and points known to fail are skipped.
Per point it writes either curve_XXXX.npz  or  curve_XXXX.failed (with the reason).

Environment variables:  CURVE_DIR (default curves)   DESIGN_M (2**M points, default 8)
                        MAX_FB (skip points with Omega_b > MAX_FB * Omega_m, default 1.0 = only Ob<Om)
"""
import json, os, time
from pathlib import Path

import numpy as np
from scipy.stats import qmc

import emu_common as C

TASK_ID = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
N_TASKS = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))

OUT = Path(os.environ.get("CURVE_DIR", "curves"))
OUT.mkdir(exist_ok=True)
M, SEED = int(os.environ.get("DESIGN_M", 8)), 0      # 2**M points (8 -> 256)
MAX_FB = float(os.environ.get("MAX_FB", 1.0))

lo = np.array([C.OK_RANGE[0], C.OM_RANGE[0], C.OB_RANGE[0], C.H_RANGE[0]])
hi = np.array([C.OK_RANGE[1], C.OM_RANGE[1], C.OB_RANGE[1], C.H_RANGE[1]])
X = qmc.scale(qmc.Sobol(d=4, scramble=True, seed=SEED).random_base2(m=M), lo, hi)

# metadata so a different box / grid can never be mixed with an old folder
meta = json.loads(json.dumps(dict(
    OK_RANGE=C.OK_RANGE, OM_RANGE=C.OM_RANGE, OB_RANGE=C.OB_RANGE, H_RANGE=C.H_RANGE, S8_REF=C.S8_REF,
    Z_MAX=C.Z_MAX, KMAX=C.KMAX, N_K=C.N_K, N_R=C.N_R, SEED=SEED)))
meta_file = OUT / "meta.json"
if not meta_file.exists():
    tmp = OUT / f"meta.{TASK_ID}.tmp"
    tmp.write_text(json.dumps(meta, indent=2))
    tmp.replace(meta_file)
assert json.loads(meta_file.read_text()) == meta, "curves/ was built with different settings"


def safe_pk(Ok, Om, Ob, h, n_try=4, jitter=1e-5):
    rng = np.random.default_rng(0)
    last = None
    for i in range(n_try):
        Om_try = Om * (1 + jitter * i * rng.standard_normal())
        try:
            k, P = C.get_pk(Ok, Om_try, Ob, h)
            return Om_try, k, P
        except Exception as e:
            last = e
    print(f"  CLASS failed at Ok={Ok:.6f} Om={Om:.6f} Ob={Ob:.4f} h={h:.3f}: {last}")
    return None, None, None, last


n_done = n_fail = 0
t_start = time.time()
for i, (Ok, Om, Ob, h) in enumerate(X):
    if i % N_TASKS != TASK_ID:
        continue
    fname = OUT / f"curve_{i:04d}.npz"
    failed = OUT / f"curve_{i:04d}.failed"
    if fname.exists() or failed.exists():
        continue
    t0 = time.time()
    if Ob > MAX_FB * Om:
        failed.write_text(f"skipped: Ob/Om = {Ob / Om:.3f} > {MAX_FB}\n")
        n_fail += 1
        continue
    #Om_used, k, P, err = safe_pk(Ok, Om, Ob, h)
    k, P = C.get_pk(Ok, Om, Ob, h)
    if k is None:
        failed.write_text(f"Ok={Ok:.6f} Om={Om:.6f} Ob={Ob:.5f} h={h:.4f} \n")
        n_fail += 1
        print(f"[task {TASK_ID}] point {i}: FAILED", flush=True)
        continue
    I0, I2 = C.radial_integrals(k, P)
    tmp = OUT / f"curve_{i:04d}.tmp.npz"
    #np.savez(tmp, Ok=Ok, Om=Om_used, Ob=Ob, h=h, I0=I0, I2=I2)
    np.savez(tmp, Ok=Ok, Om=Om, Ob=Ob, h=h, I0=I0, I2=I2)
    tmp.replace(fname)
    n_done += 1
    print(f"[task {TASK_ID}] point {i} ok ({time.time() - t0:.1f} s)  Ok={Ok:.3f} Om={Om:.4f} Ob={Ob:.4f} h={h:.3f}",
          flush=True)

print(f"[task {TASK_ID}/{N_TASKS}] finished: {n_done} built, {n_fail} failed/skipped, {time.time() - t_start:.0f} s")
