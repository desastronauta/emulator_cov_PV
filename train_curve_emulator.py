"""
Step 2. Load the curves, hold out some points, train PCA+GP, report the error on the
held-out points, then retrain on everything and save emulator.pkl.
"""
import os
import pickle
from pathlib import Path

import numpy as np

import emu_common as C

CURVE_DIR = Path(os.environ.get("CURVE_DIR", "curves"))
files = sorted(CURVE_DIR.glob("curve_*.npz"))
X, Y0, Y2 = [], [], []
for f in files:
    with np.load(f) as x:                 # the file is closed at the end of the block
        X.append([float(x["Ok"]), float(x["Om"]), float(x["Ob"]), float(x["h"])])
        Y0.append(x["I0"])
        Y2.append(x["I2"])
X, Y0, Y2 = np.array(X), np.array(Y0), np.array(Y2)
print(f"{len(X)} curves loaded")

lo = [C.OK_RANGE[0], C.OM_RANGE[0], C.OB_RANGE[0], C.H_RANGE[0]]
hi = [C.OK_RANGE[1], C.OM_RANGE[1], C.OB_RANGE[1], C.H_RANGE[1]]

# ---- held-out test -------------------------------------------------------
rng = np.random.default_rng(1)
idx = rng.permutation(len(X))
n_test = max(5, len(X) // 6)
test, train = idx[:n_test], idx[n_test:]

emu = C.CurveEmulator(lo, hi, n_components=12).fit(X[train], Y0[train], Y2[train])

print("explained variance (12 comps): %.8f" % emu.pca.explained_variance_ratio_.sum())
err0, err2 = [], []
for i in test:
    p0, p2 = emu.predict(X[i])
    err0.append(np.abs(p0 - Y0[i]).max() / np.abs(Y0[i]).max())
    err2.append(np.abs(p2 - Y2[i]).max() / np.abs(Y2[i]).max())
err0, err2 = np.array(err0), np.array(err2)
print(f"held-out ({len(test)} pts)  max|dI0|/max|I0|: median {np.median(err0):.2e}  worst {err0.max():.2e}")
print(f"held-out ({len(test)} pts)  max|dI2|/max|I2|: median {np.median(err2):.2e}  worst {err2.max():.2e}")
worst = test[np.argmax(np.maximum(err0, err2))]
print("worst point (Ok, Om, Ob, h):", X[worst])

# ---- final emulator on all points ---------------------------------------
emu = C.CurveEmulator(lo, hi, n_components=12).fit(X, Y0, Y2)
with open("emulator.pkl", "wb") as f:
    pickle.dump(emu, f)
print("saved emulator.pkl")
