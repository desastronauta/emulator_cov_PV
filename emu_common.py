"""
Shared code for the (Omega_k, Omega_m, Omega_b, h) curve emulator.

Idea: the covariance is
    C_ij = K * [ cos(alpha_ij) * (I0(r_ij) + I2(r_ij)) / 3  -  I2(r_ij) * A_ij ]
with
    I_l(r) = int dk P(k) j_l(k r)
    A_ij   = (rhat_i . s)(rhat_j . s),  s = unit vector along x_i - x_j
(this is algebraically identical to
    I0 cos(a)/3 - I2 (3 cos(2phi) + cos(a))/6   with cos(2phi) = 2 A - cos(a) ).
Only I0(r) and I2(r) depend on the cosmology, so those two curves are what we emulate.
"""
import numpy as np
from astropy.cosmology import LambdaCDM
from scipy.interpolate import CubicSpline
from scipy.special import spherical_jn
import camb
from scipy.integrate import cumulative_trapezoid

# ----------------------------------------------------------------------------
# CONFIG: edit these
# ----------------------------------------------------------------------------
OK_RANGE = (-0.6, 0.6)
OM_RANGE = (0.001, 1)
OB_RANGE = (0.001, 0.1)
H_RANGE = (0.4, 1)
S8_REF = 0.8            # CAMB is always run with this sigma8; sigma8 is applied analytically
Z_MAX = 0.11            # largest redshift of any dataset you will ever use with this emulator
KMAX = 10.0             # h/Mpc
#N_K = 20000             # dense LINEAR k grid (needed to resolve j_l(kr) oscillations)
N_R = 1000              # points of the r grid on which I0, I2 are tabulated
N_S = 0.965

N_K_LOW = 10000 ; N_K_HIGH = 20000
N_K = N_K_LOW + N_K_HIGH
K_MIN = 1e-4
K_BREAK = 0.02

def rcomh(z, Ok, Om):
    """Comoving distance in Mpc/h (H0 = 100)."""
    return LambdaCDM(H0=100, Om0=Om, Ode0=1-Om-Ok).comoving_distance(z).value


R_MAX = 2.0 * rcomh(Z_MAX, OK_RANGE[0], OM_RANGE[0]) * 1.02      # largest possible pair separation
R_GRID = np.linspace(0.0, R_MAX, N_R)
# K_DENSE = np.linspace(1e-4, KMAX, N_K)
# _DK = K_DENSE[1] - K_DENSE[0]
# _W = np.full(N_K, _DK)
# _W[0] = _W[-1] = 0.5 * _DK                          # trapezoid weights

K_DENSE = np.concatenate([
    np.geomspace(K_MIN, K_BREAK, N_K_LOW),
    np.linspace(K_BREAK, KMAX, N_K_HIGH)[1:]])
_DK = np.diff(K_DENSE)
_W = np.empty_like(K_DENSE)
_W[0] = 0.5 * _DK[0]
_W[-1] = 0.5 * _DK[-1]
_W[1:-1] = 0.5 * (_DK[:-1] + _DK[1:])

# ----------------------------------------------------------------------------
# P(k) from CAMB
# ----------------------------------------------------------------------------
def get_pk(Ok, Om, Ob, h):
    """Return k [h/Mpc], P_mm at z=0 with sigma8 = S8_REF. Adapt to your get_ptt."""
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100*h, ombh2=Ob*h*h, omch2=(Om-Ob)*h*h, omk=Ok)
    pars.InitPower.set_params(As=2.1e-9, ns=N_S)
    pars.set_matter_power(redshifts=[0], kmax=KMAX)
    try:
        results = camb.get_results(pars)
    except camb.CAMBError:
        print('Ok, Om, Ob, H0: ', Ok, Om, Ob, h*100)
        return None, None
    kh, z, pk = results.get_matter_power_spectrum(minkh=1e-4, maxkh=KMAX, npoints = 1024)
    sigma8 = results.get_sigma8()[0]
    return kh, pk[0,:]*(S8_REF/sigma8)**2

# ----------------------------------------------------------------------------
# Radial integrals I0(r), I2(r) on R_GRID
# ----------------------------------------------------------------------------
# def radial_integrals(k_in, P_in, chunk=50):
#     lnP = np.interp(np.log(K_DENSE), np.log(k_in), np.log(P_in))
#     wP = np.exp(lnP) * _W
#     I0 = np.empty(N_R)
#     I2 = np.empty(N_R)
#     for a in range(0, N_R, chunk):          # chunked so the Bessel table never sits in memory
#         kr = np.outer(R_GRID[a:a + chunk], K_DENSE)
#         I0[a:a + chunk] = spherical_jn(0, kr) @ wP
#         I2[a:a + chunk] = spherical_jn(2, kr) @ wP
#     return I0, I2

def radial_integrals(k_in, P_in, chunk=50):
    lnP = np.interp(np.log(K_DENSE),np.log(k_in),np.log(P_in))
    wP = np.exp(lnP) * _W
    I0 = np.empty(N_R)
    I2 = np.empty(N_R)
    for a in range(0, N_R, chunk):
        kr = np.outer(R_GRID[a:a + chunk],K_DENSE)
        I0[a:a + chunk] = spherical_jn(0, kr) @ wP
        I2[a:a + chunk] = spherical_jn(2, kr) @ wP
    return I0, I2
# ----------------------------------------------------------------------------
# Covariance matrix of any dataset from the two curves
# ----------------------------------------------------------------------------
def unit_vectors(ra, dec):
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=1)


def build_covariance(I0, I2, ra, dec, r_com, s8=S8_REF, block=250):
    """N x N velocity covariance from the two curves."""
    s0, s2 = CubicSpline(R_GRID, I0), CubicSpline(R_GRID, I2)
    uhat = unit_vectors(ra, dec)
    x = uhat * np.asarray(r_com)[:, None]
    N = len(x)
    C = np.empty((N, N))
    for a in range(0, N, block):
        b = min(a + block, N)
        d = x[a:b, None, :] - x[None, :, :]
        r = np.linalg.norm(d, axis=2)
        if r.max() > R_MAX:
            raise ValueError(f"pair separation {r.max():.1f} > R_MAX {R_MAX:.1f}: raise Z_MAX and rebuild")
        s = d / np.where(r > 0, r, 1.0)[..., None]
        cosa = uhat[a:b] @ uhat.T
        A = np.einsum("bnk,bk->bn", s, uhat[a:b]) * np.einsum("bnk,nk->bn", s, uhat)
        A[r == 0] = 0.0
        j0, j2 = s0(r), s2(r)
        C[a:b] = (cosa * (j0 + j2) / 3.0 - j2 * A) 
    return C * (s8 / S8_REF) ** 2


# ----------------------------------------------------------------------------
# Emulator for the two curves: PCA + one GP per component
# ----------------------------------------------------------------------------
class CurveEmulator:
    def __init__(self, lo, hi, n_components=12):
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.n_components = n_components

    def _norm(self, X):
        return (np.atleast_2d(X) - self.lo) / (self.hi - self.lo)

    def fit(self, X, Y0, Y2):
        from sklearn.decomposition import PCA
        from sklearn.gaussian_process import GaussianProcessRegressor as GPR
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel as Ck, WhiteKernel

        self.s0, self.s2 = np.abs(Y0).max(), np.abs(Y2).max()
        Y = np.hstack([Y0 / self.s0, Y2 / self.s2])
        self.pca = PCA(n_components=self.n_components).fit(Y)
        Z = self.pca.transform(Y)
        Xn = self._norm(X)
        self.gps = []
        for j in range(self.n_components):
            kern = Ck(1.0, (1e-3, 1e3)) * RBF([1.0] * Xn.shape[1], (1e-2, 1e2))
            gp = GPR(kern, normalize_y=True, n_restarts_optimizer=3, random_state=0)
            self.gps.append(gp.fit(Xn, Z[:, j]))
        return self

    def predict(self, x):
        xn = self._norm(x)
        z = np.array([[gp.predict(xn)[0] for gp in self.gps]])
        y = self.pca.inverse_transform(z)[0]
        return y[:N_R] * self.s0, y[N_R:] * self.s2