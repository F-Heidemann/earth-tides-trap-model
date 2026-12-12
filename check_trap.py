"""Fast independent evaluation of the trap model, for checking the paper.

Uses the single-magnet field of scan_zmode.py (supplement Eqs. S4-S8) and
fixed Gauss-Legendre quadrature over the sheet instead of dblquad, so every
number quoted in the README and the paper text is regenerated in about a minute:

    python3 check_trap.py
"""

import numpy as np
from scipy.optimize import brentq

import scan_zmode as Z

MU0, A, B, C = Z.mu0, Z.a, Z.b, Z.c
L, DELTA, RHO = Z.L, Z.delta, Z.rho
BR0 = 1.48
M0 = BR0 / MU0
M_SHEET = RHO * L ** 2 * DELTA          # 0.901 g, graphite only
M_TABLE = 1.19e-3                       # Table I: graphite + mirror
CHI_AB, CHI_C = -8.2e-5, -5.82e-4

_x, _w = np.polynomial.legendre.leggauss(40)
_XS, _YS = np.meshgrid(_x * L / 2, _x * L / 2)
_W = np.outer(_w, _w) * (L / 2) ** 2


def field(X, Y, Zc, M=M0):
    """Field of the 2x2 checkerboard (top face at z = 0), as in scan_zmode."""
    out = [0.0, 0.0, 0.0]
    for sx, sy, s in ((1, 1, 1), (-1, -1, 1), (1, -1, -1), (-1, 1, -1)):
        args = (X + sx * A, Y + sy * B, Zc + C)
        comps = (Z.Bx_single(*args), Z.By_single(*args), Z.Bz_single(*args))
        for i in range(3):
            out[i] = out[i] + s * MU0 * M * comps[i]
    return out


def u_mag(z, x0=0.0, y0=0.0, chi_ab=CHI_AB, chi_c=CHI_C, phi=np.pi / 4,
          M=M0):
    """Supplement Eq. S9 for the sheet centred at (x0, y0, z)."""
    X = _XS * np.cos(phi) - _YS * np.sin(phi) + x0
    Y = _XS * np.sin(phi) + _YS * np.cos(phi) + y0
    bx, by, bz = field(X, Y, np.full_like(X, z), M)
    return -(DELTA / (2 * MU0)) * np.sum(
        _W * (chi_ab * (bx ** 2 + by ** 2) + chi_c * bz ** 2))


def lift(z, **kw):
    """Upward magnetic force (N) on the sheet at height z."""
    h = 1e-6
    return -(u_mag(z + h, **kw) - u_mag(z - h, **kw)) / (2 * h)


def trap(mass, g=9.81, **kw):
    """Lowest stable equilibrium and stiffnesses (N/m) for sheet mass ``mass``."""
    zs = np.linspace(DELTA / 2, 2e-2, 200)
    f = np.array([mass * g - lift(z, **kw) for z in zs])
    roots = [brentq(lambda z: mass * g - lift(z, **kw), zs[i], zs[i + 1])
             for i in range(len(zs) - 1) if f[i] < 0 < f[i + 1]]
    z0 = roots[0]
    h, hx = 2e-5, 1e-4
    kz = (u_mag(z0 + h, **kw) - 2 * u_mag(z0, **kw) + u_mag(z0 - h, **kw)) / h ** 2
    kx = (u_mag(z0, x0=hx, **kw) - 2 * u_mag(z0, **kw)
          + u_mag(z0, x0=-hx, **kw)) / hx ** 2
    return dict(z0=z0, kz=kz, kx=kx, fz=np.sqrt(kz / mass) / (2 * np.pi))


def main():
    # Field of one magnet against the exact on-axis result (centre origin)
    exact = lambda u: (np.arctan(A * B / (u * np.sqrt(A * A + B * B + u * u))))
    for d in (0.01, 0.05):
        code = Z.Bz_single(0.0, 0.0, d)
        ref = (exact(d - C) - exact(d + C)) / np.pi
        print(f"on-axis Bz/(mu0 M) at {d} m: code {code:.8e}, exact {ref:.8e}")

    print("\nmass (g)  z_eq (mm)  k_z (N/m)  k_x (N/m)  k_z/k_x  f_z (Hz)")
    for m in (0.6, M_SHEET * 1e3, 1.0, M_TABLE * 1e3, 1.4, 2.0, 2.5):
        r = trap(m * 1e-3)
        print(f"{m:7.3f}  {r['z0']*1e3:9.3f}  {r['kz']:9.3f}  {r['kx']:9.4f}"
              f"  {r['kz']/r['kx']:7.1f}  {r['fz']:8.2f}")

    iso = trap(M_SHEET, chi_ab=-207e-6, chi_c=-207e-6)
    print(f"\nisotropic chi = -207 ppm, 0.901 g: k_x = {iso['kx']:+.4f} N/m "
          "(negative: laterally unstable at phi = pi/4)")

    for lab, m in (("0.901 g", M_SHEET), ("1.19 g", M_TABLE)):
        k0 = trap(m)["kz"]
        dB = {s: trap(m, M=M0 * s)["kz"] / k0 - 1 for s in (0.9, 1.07, 1.1)}
        dchi = trap(m, chi_ab=1.1 * CHI_AB, chi_c=1.1 * CHI_C)["kz"] / k0 - 1
        dg = (trap(m, g=9.81 * (1 + 1e-4))["kz"] / k0 - 1) / 1e-4
        gmax = lift(DELTA / 2) / (m * 9.81)
        print(f"\nm = {lab}: dk/k for B_r x0.9 {dB[0.9]:+.3f}, x1.07 "
              f"{dB[1.07]:+.3f}, x1.1 {dB[1.1]:+.3f}; chi x1.1 {dchi:+.3f}")
        print(f"  dln k/dln g = {dg:.3f} -> 20x lunar tide (2e-6 g): "
              f"{dg*2:.2f} ppm in k, {dg:.2f} ppm in f")
        print(f"  contact at z = delta/2: g_max = {gmax:.3f} g, "
              f"B_r,min = {BR0/np.sqrt(gmax):.3f} T")


if __name__ == "__main__":
    main()
