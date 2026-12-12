#!/usr/bin/env python3
"""
X-mode spring-constant scans (kx only), with robust, smooth behaviour.

Key changes vs your current x-mode script
----------------------------------------
1) z_eq is found by solving dU_tot/dz = 0 using brentq on spline derivatives,
   with branch tracking and an explicit stability check (d²U_tot/dz² > 0).

2) kx_mag_base(z) is still precomputed ONCE vs z from finite differences in x,
   but defaults to a 5-point stencil (less noisy than 3-point).

No 2D (x,z) scans are performed during parameter scans.
"""

import time
import csv
import os
from functools import lru_cache

import numpy as np
from numpy import pi
from scipy.integrate import dblquad
from scipy.interpolate import UnivariateSpline
from scipy.optimize import brentq
import matplotlib.pyplot as plt


# ------------------------- Constants & base parameters -------------------------

mu0 = 4 * pi * 1e-7   # magnetic constant (H/m)

# Graphite parameters
chi_ab_base = -207e-6     # susceptibility in the xy-plane
chi_c_base  = -207e-6    # susceptibility along z
rho         = 1442        # density of graphite (kg/m^3)
L           = 0.025       # side length of square graphite sheet (m)
delta       = 0.001       # thickness of sheet (m)
mass_base   = rho * L**2 * delta   # base mass of sheet (kg)

# Magnet geometry
a = 0.5 * 0.025           # half-length of magnet (x)
b = a                     # half-length (y)
c = 0.5 * 0.0125          # half-height (z)

# Magnetization (base)
Remanence_base = 1.48     # Tesla
M_base = Remanence_base / mu0  # A/m

# Base gravity
g_base = 9.81  # m/s^2


# ------------------------- B-field of a single rectangular magnet -------------------------

def f1(x, y, z):
    num = (x + a) * (y + b)
    den = (z + c) * np.sqrt((x + a)**2 + (y + b)**2 + (z + c)**2)
    return np.arctan(num / den)

def f2(x, y, z):
    num = np.sqrt((x + a)**2 + (y - b)**2 + (z + c)**2) + b - y
    den = np.sqrt((x + a)**2 + (y + b)**2 + (z + c)**2) - b - y
    return num / den

def Bx_single(x, y, z):
    return (1.0 / (4 * pi)) * np.log(
        f2(-x, y, -z) * f2(x, y, z) /
        (f2(x, y, -z) * f2(-x, y, z))
    )

def By_single(x, y, z):
    return (1.0 / (4 * pi)) * np.log(
        f2(-y, x, -z) * f2(y, x, z) /
        (f2(y, x, -z) * f2(-y, x, z))
    )

def Bz_single(x, y, z):
    return -(1.0 / (4 * pi)) * (
        f1(-x, y, z) + f1(-x, y, -z) + f1(-x, -y, z) + f1(-x, -y, -z) +
        f1(x, y, z)  + f1(x, y, -z)  + f1(x, -y, z)  + f1(x, -y, -z)
    )


# ------------------------- 4-magnet configuration (for M_base) -------------------------

# NOTE: maxsize=None can grow large because dblquad evaluates many float coordinates.
# If memory becomes an issue, set a finite maxsize (e.g. 200000).

@lru_cache(maxsize=None)
def Btx_base(x, y, z):
    return (
        mu0 * M_base * Bx_single(x + a, y + b, z + c)
        + mu0 * M_base * Bx_single(x - a, y - b, z + c)
        - mu0 * M_base * Bx_single(x + a, y - b, z + c)
        - mu0 * M_base * Bx_single(x - a, y + b, z + c)
    )

@lru_cache(maxsize=None)
def Bty_base(x, y, z):
    return (
        mu0 * M_base * By_single(x + a, y + b, z + c)
        + mu0 * M_base * By_single(x - a, y - b, z + c)
        - mu0 * M_base * By_single(x + a, y - b, z + c)
        - mu0 * M_base * By_single(x - a, y + b, z + c)
    )

@lru_cache(maxsize=None)
def Btz_base(x, y, z):
    return (
        mu0 * M_base * Bz_single(x + a, y + b, z + c)
        + mu0 * M_base * Bz_single(x - a, y - b, z + c)
        - mu0 * M_base * Bz_single(x + a, y - b, z + c)
        - mu0 * M_base * Bz_single(x - a, y + b, z + c)
    )


# ------------------------- Magnetic potential at base parameters -------------------------

def U_mag_base(z, phi, x0=0.0, y0=0.0, chi_ab=chi_ab_base, chi_c=chi_c_base):
    """
    Magnetic potential energy for the graphite sheet centered at (x0, y0, z),
    with in-plane rotation phi. Base magnetization and susceptibilities.
    """
    def integrand_c(y, x):
        X = x * np.cos(phi) - y * np.sin(phi) + x0
        Y = x * np.sin(phi) + y * np.cos(phi) + y0
        return chi_c * (Btz_base(X, Y, z)**2)

    def integrand_ab(y, x):
        X = x * np.cos(phi) - y * np.sin(phi) + x0
        Y = x * np.sin(phi) + y * np.cos(phi) + y0
        return chi_ab * (Btx_base(X, Y, z)**2 + Bty_base(X, Y, z)**2)

    x_min, x_max = -L / 2, L / 2
    y_min, y_max = -L / 2, L / 2

    EPSABS = 1e-9
    EPSREL = 1e-7

    res_c, _ = dblquad(
        integrand_c,
        x_min, x_max,
        lambda x: y_min, lambda x: y_max,
        epsabs=EPSABS, epsrel=EPSREL,
    )
    res_ab, _ = dblquad(
        integrand_ab,
        x_min, x_max,
        lambda x: y_min, lambda x: y_max,
        epsabs=EPSABS, epsrel=EPSREL,
    )

    # U = - (delta / (2 mu0)) ∫ χ B^2 dA
    return float(-(delta / (2 * mu0)) * (res_c + res_ab))


# ------------------------- Spline construction -------------------------

def make_spline(zs, vals, k=3, smoothing_rel=1e-6):
    zs = np.asarray(zs, dtype=float)
    vals = np.asarray(vals, dtype=float)

    v_scale = float(np.max(vals) - np.min(vals))
    if v_scale <= 0:
        s = 0.0
    else:
        s = len(zs) * (smoothing_rel * v_scale)**2

    return UnivariateSpline(zs, vals, k=k, s=s)

def build_splines_U0_and_kx(
    phi, z_lo, z_hi, nz,
    hx_x=1e-3,
    stencil="5pt",            # "3pt" or "5pt"
    smoothing_rel_U=1e-6,
    smoothing_rel_kx=1e-3,
    verbose=True,
):
    """
    Build:
      - spline_U0(z): base magnetic potential at x0=0
      - spline_U0_d1(z), spline_U0_d2(z): derivatives for robust equilibrium finding
      - spline_kx_mag(z): base magnetic x-curvature at x=0 vs z

    This performs (per z):
      - 3 dblquad evaluations if stencil="3pt"  (x=0, ±h)
      - 5 dblquad evaluations if stencil="5pt"  (x=0, ±h, ±2h)
    ONCE, then all scans reuse the splines.
    """
    zs = np.linspace(z_lo, z_hi, nz)
    U0 = np.empty_like(zs, dtype=float)

    if stencil not in ("3pt", "5pt"):
        raise ValueError("stencil must be '3pt' or '5pt'")

    if stencil == "3pt":
        Up = np.empty_like(zs, dtype=float)
        Um = np.empty_like(zs, dtype=float)
    else:
        Up1 = np.empty_like(zs, dtype=float)
        Um1 = np.empty_like(zs, dtype=float)
        Up2 = np.empty_like(zs, dtype=float)
        Um2 = np.empty_like(zs, dtype=float)

    t0 = time.time()
    for i, z in enumerate(zs):
        if verbose and (i % max(1, nz // 10) == 0):
            print(f"  grids: {i+1:4d}/{nz}   z = {z:.4e} m")

        U0[i] = U_mag_base(z, phi, x0=0.0)

        if stencil == "3pt":
            Up[i] = U_mag_base(z, phi, x0=+hx_x)
            Um[i] = U_mag_base(z, phi, x0=-hx_x)
        else:
            Up1[i] = U_mag_base(z, phi, x0=+hx_x)
            Um1[i] = U_mag_base(z, phi, x0=-hx_x)
            Up2[i] = U_mag_base(z, phi, x0=+2.0*hx_x)
            Um2[i] = U_mag_base(z, phi, x0=-2.0*hx_x)

    if verbose:
        print(f"  -> magnetic grids computed in {time.time() - t0:.1f} s")

    if stencil == "3pt":
        kx_mag = (Up - 2.0 * U0 + Um) / (hx_x**2)
    else:
        # 5-point stencil for second derivative at 0:
        # f''(0) ≈ (-f(2h)+16f(h)-30f(0)+16f(-h)-f(-2h)) / (12 h^2)
        kx_mag = (-Up2 + 16.0*Up1 - 30.0*U0 + 16.0*Um1 - Um2) / (12.0 * hx_x**2)

    spline_U0 = make_spline(zs, U0, k=3, smoothing_rel=smoothing_rel_U)
    spline_U0_d1 = spline_U0.derivative(1)
    spline_U0_d2 = spline_U0.derivative(2)

    spline_kx_mag = make_spline(zs, kx_mag, k=3, smoothing_rel=smoothing_rel_kx)

    return zs, U0, kx_mag, spline_U0, spline_U0_d1, spline_U0_d2, spline_kx_mag


# ------------------------- Robust z-equilibrium (root of dU/dz) -------------------------

def _dedupe_sorted(vals, tol=1e-9):
    out = []
    for v in vals:
        if not out or abs(v - out[-1]) > tol:
            out.append(v)
    return out

def find_z_equilibrium_root(
    spline_U0,
    spline_U0_d1,
    spline_U0_d2,
    mag_scale,
    mass,
    g,
    z_lo,
    z_hi,
    z_prev=None,
    n_dense=800,
):
    """
    Find z_eq by solving:
        dU_tot/dz = mag_scale * U0'(z) + m g = 0
    using brentq on sign-change brackets from a dense grid.

    Stability check:
        d²U_tot/dz² = mag_scale * U0''(z) > 0
    """
    def dU(z):
        return float(mag_scale * spline_U0_d1(z) + mass * g)

    def U_tot(z):
        return float(mag_scale * spline_U0(z) + mass * g * z)

    zs = np.linspace(z_lo, z_hi, n_dense)
    dvals = np.array([dU(z) for z in zs], dtype=float)

    roots = []
    for i in range(len(zs) - 1):
        z0, z1 = float(zs[i]), float(zs[i+1])
        f0, f1 = float(dvals[i]), float(dvals[i+1])

        if not np.isfinite(f0) or not np.isfinite(f1):
            continue

        if f0 == 0.0:
            root = z0
        elif f1 == 0.0:
            root = z1
        elif f0 * f1 > 0.0:
            continue
        else:
            try:
                root = float(brentq(dU, z0, z1))
            except ValueError:
                continue

        Upp = float(mag_scale * spline_U0_d2(root))
        if Upp <= 0.0:
            continue  # not a stable minimum

        roots.append(root)

    roots.sort()
    roots = _dedupe_sorted(roots, tol=1e-9)

    if not roots:
        return None, None

    # Branch choice:
    # - if no previous point: choose the lowest total potential
    # - else: choose the closest in z to previous
    if z_prev is None:
        z_eq = min(roots, key=lambda z: U_tot(z))
    else:
        z_eq = min(roots, key=lambda z: abs(z - z_prev))

    return float(z_eq), float(U_tot(z_eq))


def eval_kx_at_zeq(spline_kx_mag, z_eq, mag_scale, mass):
    """
    kx(z_eq) = mag_scale * kx_mag_base(z_eq)
    Returns (kx, fx). If kx<=0, returns (nan, nan).
    """
    kx_mag_base = float(spline_kx_mag(z_eq))
    kx = float(mag_scale * kx_mag_base)
    if kx <= 0:
        return np.nan, np.nan
    fx = float(np.sqrt(kx / mass) / (2 * pi))
    return kx, fx


# ------------------------- Export + plotting helpers (x-mode only) -------------------------

def save_scan_1d_xmode(
    folder,
    file_tag,
    param_header,
    param_values,
    kx_values,
    z_eq_values,
    fx_values,
    kx0,
    xlabel=None,
    title=None,
):
    if xlabel is None:
        xlabel = param_header
    if title is None:
        title = f"kx/kx0 vs {param_header}"

    os.makedirs(folder, exist_ok=True)

    param_values = np.asarray(param_values, dtype=float)
    kx_values = np.asarray(kx_values, dtype=float)
    z_eq_values = np.asarray(z_eq_values, dtype=float)
    fx_values = np.asarray(fx_values, dtype=float)

    kx_frac = kx_values / kx0

    csv_path = os.path.join(folder, f"{file_tag}_scan_xmode.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([param_header, "kx [N/m]", "kx/kx0", "z_eq [m]", "fx [Hz]"])
        for p, kx, kxf, z, fx in zip(param_values, kx_values, kx_frac, z_eq_values, fx_values):
            writer.writerow([p, kx, kxf, z, fx])
    print(f"  -> saved CSV to {csv_path}")

    npz_path = os.path.join(folder, f"{file_tag}_scan_xmode.npz")
    np.savez(
        npz_path,
        param_values=param_values,
        kx=kx_values,
        kx_over_kx0=kx_frac,
        z_eq=z_eq_values,
        fx=fx_values,
        kx0=kx0,
        param_header=param_header,
    )
    print(f"  -> saved NPZ to {npz_path}")

    png_path = os.path.join(folder, f"kx_over_kx0_vs_{file_tag}.png")
    plt.figure(figsize=(7, 5))
    plt.plot(param_values, kx_frac, "-")
    plt.xlabel(xlabel)
    plt.ylabel(r"$k_x / k_{x0}$")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(png_path, dpi=300)
    plt.close()
    print(f"  -> saved plot to {png_path}")


def save_scan_2d_kxfrac_vs_kzfrac(
    folder,
    file_tag,
    kz_over_kz0,
    kx_over_kx0,
    m_values=None,
    z_eq_values=None,
    kx_values=None,
    kz_values=None,
    kx0=None,
    kz0=None,
    xlabel=None,
    ylabel=None,
    title=None,
):
    """
    Save + plot a 2D trajectory: (kz/kz0) on x-axis and (kx/kx0) on y-axis.
    Intended for mass scans (or any scan where both kx and kz are evaluated at equilibrium).
    """
    os.makedirs(folder, exist_ok=True)

    x = np.asarray(kz_over_kz0, dtype=float)
    y = np.asarray(kx_over_kx0, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)

    n_bad = int(np.size(mask) - np.count_nonzero(mask))
    if n_bad:
        print(f"  -> warning: {n_bad} invalid points (NaN/inf) in 2D trace; plot will break across gaps")

    if xlabel is None:
        xlabel = r"$k_z / k_{z0}$"
    if ylabel is None:
        ylabel = r"$k_x / k_{x0}$"
    if title is None:
        title = r"Fractional $k_x/k_{x0}$ vs fractional $k_z/k_{z0}$"

    npz_path = os.path.join(folder, f"{file_tag}_kxfrac_vs_kzfrac.npz")
    np.savez(
        npz_path,
        kz_over_kz0=x,
        kx_over_kx0=y,
        mask=mask,
        m=m_values,
        z_eq=z_eq_values,
        kx=kx_values,
        kz=kz_values,
        kx0=kx0,
        kz0=kz0,
    )
    print(f"  -> saved NPZ to {npz_path}")

    png_path = os.path.join(folder, f"{file_tag}_kx_over_kx0_vs_kz_over_kz0.png")
    plt.figure(figsize=(7, 5))
    # Keep NaNs so Matplotlib breaks the line instead of connecting across missing points.
    x_plot = x.copy()
    y_plot = y.copy()
    x_plot[~mask] = np.nan
    y_plot[~mask] = np.nan
    plt.plot(x_plot, y_plot, "-")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(png_path, dpi=300)
    plt.close()
    print(f"  -> saved plot to {png_path}")


def plot_z_eq_vs_param(folder, xvals, z_eq_m, xlabel, fname):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, fname)
    plt.figure(figsize=(7, 5))
    plt.plot(xvals, z_eq_m, "-")
    plt.xlabel(xlabel)
    plt.ylabel(r"$z_{\mathrm{eq}}$ [m]")
    plt.title(r"Equilibrium height $z_{\mathrm{eq}}$")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"  -> saved diagnostic plot to {path}")

def plot_kx_mag_vs_z(folder, z_m, kx_mag_base, fname="kx_mag_base_vs_z.png"):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, fname)
    plt.figure(figsize=(7, 5))
    plt.plot(z_m, kx_mag_base, "-")
    plt.xlabel("z [m]")
    plt.ylabel(r"$k_{x,\mathrm{mag,base}}(z)$ [N/m]")
    plt.title(r"Base magnetic x-curvature $k_{x,\mathrm{mag,base}}(z)$")
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"  -> saved diagnostic plot to {path}")


# ------------------------- 1D scans (x-mode only) -------------------------

def scan_kx_vs_Rm(
    spline_U0, spline_U0_d1, spline_U0_d2, spline_kx_mag,
    z_lo, z_hi,
    Rm_min=0.8, Rm_max=2.2, n_Rm=101,
    mass=mass_base, g=g_base,
    n_dense_derivative=800,
):
    Rm_values = np.linspace(Rm_min, Rm_max, n_Rm)
    Rm0 = Remanence_base

    kx_values = np.full_like(Rm_values, np.nan, dtype=float)
    fx_values = np.full_like(Rm_values, np.nan, dtype=float)
    z_values  = np.full_like(Rm_values, np.nan, dtype=float)

    z_prev = None
    for i, Rm in enumerate(Rm_values):
        mag_scale = (Rm / Rm0) ** 2
        print(f"[Rm-scan] {i+1:4d}/{n_Rm}   Rm={Rm:.6f} T  scale={mag_scale:.6f}")

        z_eq, _ = find_z_equilibrium_root(
            spline_U0=spline_U0,
            spline_U0_d1=spline_U0_d1,
            spline_U0_d2=spline_U0_d2,
            mag_scale=mag_scale,
            mass=mass,
            g=g,
            z_lo=z_lo,
            z_hi=z_hi,
            z_prev=z_prev,
            n_dense=n_dense_derivative,
        )
        if z_eq is None:
            print("  -> no stable z minimum in this range")
            continue

        kx, fx = eval_kx_at_zeq(spline_kx_mag, z_eq, mag_scale, mass)

        z_values[i] = z_eq
        kx_values[i] = kx
        fx_values[i] = fx
        z_prev = z_eq

        print(f"  -> z_eq={z_eq:.6e} m,  kx={kx:.6e} N/m,  fx={fx:.6e} Hz")

    return Rm_values, kx_values, z_values, fx_values


def scan_kx_vs_g(
    spline_U0, spline_U0_d1, spline_U0_d2, spline_kx_mag,
    z_lo, z_hi,
    g_min=None, g_max=None,
    g_center=g_base, rel_span=1e-7, n_g=101,
    mass=mass_base,
    n_dense_derivative=800,
):
    if (g_min is not None) and (g_max is not None):
        g_values = np.linspace(float(g_min), float(g_max), int(n_g))
    else:
        dg = g_center * rel_span
        g_values = np.linspace(g_center - dg, g_center + dg, n_g)
    mag_scale = 1.0

    kx_values = np.full_like(g_values, np.nan, dtype=float)
    fx_values = np.full_like(g_values, np.nan, dtype=float)
    z_values  = np.full_like(g_values, np.nan, dtype=float)

    z_prev = None
    for i, g_val in enumerate(g_values):
        print(f"[g-scan]  {i+1:4d}/{n_g}   g={g_val:.10f} m/s^2")

        z_eq, _ = find_z_equilibrium_root(
            spline_U0=spline_U0,
            spline_U0_d1=spline_U0_d1,
            spline_U0_d2=spline_U0_d2,
            mag_scale=mag_scale,
            mass=mass,
            g=g_val,
            z_lo=z_lo,
            z_hi=z_hi,
            z_prev=z_prev,
            n_dense=n_dense_derivative,
        )
        if z_eq is None:
            print("  -> no stable z minimum in this range")
            continue

        kx, fx = eval_kx_at_zeq(spline_kx_mag, z_eq, mag_scale, mass)

        z_values[i] = z_eq
        kx_values[i] = kx
        fx_values[i] = fx
        z_prev = z_eq

        print(f"  -> z_eq={z_eq:.6e} m,  kx={kx:.6e} N/m,  fx={fx:.6e} Hz")

    return g_values, kx_values, z_values, fx_values


def scan_kx_vs_mass(
    spline_U0, spline_U0_d1, spline_U0_d2, spline_kx_mag,
    z_lo, z_hi,
    mass_min=None, mass_max=None, n_mass=101,
    g=g_base,
    n_dense_derivative=800,
):
    if mass_min is None:
        mass_min = 0.5 * mass_base
    if mass_max is None:
        mass_max = 2.0 * mass_base

    m_values = np.linspace(mass_min, mass_max, n_mass)
    mag_scale = 1.0

    kx_values = np.full_like(m_values, np.nan, dtype=float)
    fx_values = np.full_like(m_values, np.nan, dtype=float)
    z_values  = np.full_like(m_values, np.nan, dtype=float)

    z_prev = None
    for i, m in enumerate(m_values):
        print(f"[mass-scan] {i+1:4d}/{n_mass}   m={m:.6e} kg")

        z_eq, _ = find_z_equilibrium_root(
            spline_U0=spline_U0,
            spline_U0_d1=spline_U0_d1,
            spline_U0_d2=spline_U0_d2,
            mag_scale=mag_scale,
            mass=m,
            g=g,
            z_lo=z_lo,
            z_hi=z_hi,
            z_prev=z_prev,
            n_dense=n_dense_derivative,
        )
        if z_eq is None:
            print("  -> no stable z minimum in this range")
            continue

        kx, fx = eval_kx_at_zeq(spline_kx_mag, z_eq, mag_scale, m)

        z_values[i] = z_eq
        kx_values[i] = kx
        fx_values[i] = fx
        z_prev = z_eq

        print(f"  -> z_eq={z_eq:.6e} m,  kx={kx:.6e} N/m,  fx={fx:.6e} Hz")

    return m_values, kx_values, z_values, fx_values


def scan_kx_vs_chi_scale(
    spline_U0, spline_U0_d1, spline_U0_d2, spline_kx_mag,
    z_lo, z_hi,
    chi_scale_min=0.8, chi_scale_max=1.4, n_chi=31,
    mass=mass_base, g=g_base,
    n_dense_derivative=800,
):
    s_values = np.linspace(chi_scale_min, chi_scale_max, n_chi)

    kx_values = np.full_like(s_values, np.nan, dtype=float)
    fx_values = np.full_like(s_values, np.nan, dtype=float)
    z_values  = np.full_like(s_values, np.nan, dtype=float)

    z_prev = None
    for i, s in enumerate(s_values):
        mag_scale = s  # because U_mag ∝ χ
        print(f"[chi-scan]  {i+1:4d}/{n_chi}   s={s:.6f}")

        z_eq, _ = find_z_equilibrium_root(
            spline_U0=spline_U0,
            spline_U0_d1=spline_U0_d1,
            spline_U0_d2=spline_U0_d2,
            mag_scale=mag_scale,
            mass=mass,
            g=g,
            z_lo=z_lo,
            z_hi=z_hi,
            z_prev=z_prev,
            n_dense=n_dense_derivative,
        )
        if z_eq is None:
            print("  -> no stable z minimum in this range")
            continue

        kx, fx = eval_kx_at_zeq(spline_kx_mag, z_eq, mag_scale, mass)

        z_values[i] = z_eq
        kx_values[i] = kx
        fx_values[i] = fx
        z_prev = z_eq

        print(f"  -> z_eq={z_eq:.6e} m,  kx={kx:.6e} N/m,  fx={fx:.6e} Hz")

    return s_values, kx_values, z_values, fx_values


# ------------------------- Main -------------------------

if __name__ == "__main__":
    # Switches
    DO_RM_SCAN = False
    DO_G_SCAN = True
    DO_MASS_SCAN = True
    DO_CHI_SCAN = False

    # Diagnostics
    DO_DIAG_PLOT_KX_MAG_VS_Z = True
    DO_DIAG_PLOT_ZEQ_VS_MASS = True
    DO_DIAG_PLOT_ZEQ_VS_G = True

    # Settings
    phi_fixed = pi / 4
    z_lo = 0.5 * delta
    z_hi = 5 * c
    nz_scan = 200

    # Lateral finite-difference step for kx_mag_base(z)
    hx_x = 1e-3  # meters (larger than 5e-4 reduces noise amplification)

    print("\n=== Building base splines for x-mode (U0(z) and kx_mag(z)) ===")
    zs, U0_vals, kx_mag_vals, spline_U0, spline_U0_d1, spline_U0_d2, spline_kx_mag = build_splines_U0_and_kx(
        phi_fixed,
        z_lo,
        z_hi,
        nz_scan,
        hx_x=hx_x,
        stencil="5pt",
        smoothing_rel_U=1e-6,
        smoothing_rel_kx=1e-3,
        verbose=True,
    )

    print("\n=== Computing baseline z0 and kx0 ===")
    z0, _ = find_z_equilibrium_root(
        spline_U0=spline_U0,
        spline_U0_d1=spline_U0_d1,
        spline_U0_d2=spline_U0_d2,
        mag_scale=1.0,
        mass=mass_base,
        g=g_base,
        z_lo=z_lo,
        z_hi=z_hi,
        z_prev=None,
        n_dense=1200,
    )
    if z0 is None:
        raise RuntimeError("No stable z minimum found for base parameters.")

    kx0, fx0 = eval_kx_at_zeq(spline_kx_mag, z0, mag_scale=1.0, mass=mass_base)
    kz0 = float(1.0 * spline_U0_d2(z0))
    if (not np.isfinite(kz0)) or (kz0 <= 0.0):
        raise RuntimeError("kz0 is not positive/finite at the base equilibrium.")
    if not np.isfinite(kx0):
        raise RuntimeError("kx0 is not positive/finite at the base equilibrium.")

    print(f"  z0  = {z0:.6e} m")
    print(f"  kx0 = {kx0:.6e} N/m")
    print(f"  kz0 = {kz0:.6e} N/m")
    print(f"  fx0 = {fx0:.6e} Hz")

    if DO_DIAG_PLOT_KX_MAG_VS_Z:
        plot_kx_mag_vs_z(folder="diagnostics", z_m=zs, kx_mag_base=kx_mag_vals)

    # ----------------- Scans -----------------

    if DO_RM_SCAN:
        print("\n--- scan: kx/kx0 vs Rm ---")
        Rm_vals, kx_Rm, z_Rm, fx_Rm = scan_kx_vs_Rm(
            spline_U0, spline_U0_d1, spline_U0_d2, spline_kx_mag,
            z_lo, z_hi,
            Rm_min=0.8, Rm_max=2.2, n_Rm=101,
            mass=mass_base, g=g_base,
            n_dense_derivative=1000,
        )
        save_scan_1d_xmode(
            folder="scan_Rm_xmode",
            file_tag="Rm",
            param_header="Rm [T]",
            param_values=Rm_vals,
            kx_values=kx_Rm,
            z_eq_values=z_Rm,
            fx_values=fx_Rm,
            kx0=kx0,
            xlabel=r"$R_m$ [T]",
            title=r"Fractional x-mode spring constant $k_x/k_{x0}$ vs $R_m$",
        )

    if DO_G_SCAN:
        print("\n--- scan: kx/kx0 vs g (wide) ---")
        g_vals, kx_g, z_g, fx_g = scan_kx_vs_g(
            spline_U0, spline_U0_d1, spline_U0_d2, spline_kx_mag,
            z_lo, z_hi,
            g_min=0.1 * g_base, g_max=3.0 * g_base, n_g=201,
            mass=mass_base,
            n_dense_derivative=2500,
        )
        g_mult = g_vals / g_base

        save_scan_1d_xmode(
            folder="scan_g_wide_xmode",
            file_tag="g_wide",
            param_header="g [×g0]",
            param_values=g_mult,
            kx_values=kx_g,
            z_eq_values=z_g,
            fx_values=fx_g,
            kx0=kx0,
            xlabel=r"$g$",
            title=r"Fractional x-mode spring constant $k_x/k_{x0}$ vs $g$ (wide)",
        )

        # Build kx/kx0 vs kz/kz0 using the *same scan ordering* as the g scan above:
        # we simply replace the x-axis parameter by kz/kz0 evaluated at z_eq(g).
        kz_g = np.full_like(g_vals, np.nan, dtype=float)
        mask_zg = np.isfinite(z_g)
        if np.any(mask_zg):
            kz_g[mask_zg] = 1.0 * spline_U0_d2(z_g[mask_zg])

        save_scan_2d_kxfrac_vs_kzfrac(
            folder="scan_g_wide_xmode",
            file_tag="g_wide",
            kz_over_kz0=kz_g / kz0,
            kx_over_kx0=kx_g / kx0,
            m_values=g_mult,  # stored for reference (g in multiples of g0)
            z_eq_values=z_g,
            kx_values=kx_g,
            kz_values=kz_g,
            kx0=kx0,
            kz0=kz0,
            xlabel=r"$k_z / k_{z0}$",
            ylabel=r"$k_x / k_{x0}$",
            title=r"Fractional $k_x/k_{x0}$ vs fractional $k_z/k_{z0}$ (g wide scan)",
        )

        if DO_DIAG_PLOT_ZEQ_VS_G:
            plot_z_eq_vs_param(
                folder="diagnostics",
                xvals=g_mult,
                z_eq_m=z_g,
                xlabel=r"$g$",
                fname="z_eq_vs_g_wide.png",
            )
    if DO_MASS_SCAN:
        print("\n--- scan: kx/kx0 vs mass (OUTPUT IN GRAMS) ---")
        m_vals_kg, kx_m, z_m, fx_m = scan_kx_vs_mass(
            spline_U0, spline_U0_d1, spline_U0_d2, spline_kx_mag,
            z_lo, z_hi,
            mass_min=0.5 * mass_base, mass_max=2.0 * mass_base, n_mass=101,
            g=g_base,
            n_dense_derivative=1200,
        )

        # Convert to grams for output only
        m_vals_g = 1e3 * m_vals_kg

        # Evaluate z-mode spring constant at equilibrium:
        #   U_tot(z) = mag_scale * U0(z) + m g z  =>  k_z = d^2U_tot/dz^2 = mag_scale * U0''(z)
        kz_m = np.full_like(m_vals_kg, np.nan, dtype=float)
        mask_z = np.isfinite(z_m)
        if np.any(mask_z):
            kz_m[mask_z] = 1.0 * spline_U0_d2(z_m[mask_z])

        # 2D plot requested: kx/kx0 versus kz/kz0 (mass varied implicitly)
        save_scan_2d_kxfrac_vs_kzfrac(
            folder="scan_mass_xmode",
            file_tag="mass",
            kz_over_kz0=kz_m / kz0,
            kx_over_kx0=kx_m / kx0,
            m_values=m_vals_g,
            z_eq_values=z_m,
            kx_values=kx_m,
            kz_values=kz_m,
            kx0=kx0,
            kz0=kz0,
            xlabel=r"$k_z / k_{z0}$",
            ylabel=r"$k_x / k_{x0}$",
            title=r"Fractional $k_x/k_{x0}$ vs fractional $k_z/k_{z0}$ (mass scan)",
        )

        save_scan_1d_xmode(
            folder="scan_mass_xmode",
            file_tag="mass",
            param_header="mass [g]",
            param_values=m_vals_g,
            kx_values=kx_m,
            z_eq_values=z_m,
            fx_values=fx_m,
            kx0=kx0,
            xlabel="mass [g]",
            title=r"Fractional x-mode spring constant $k_x/k_{x0}$ vs mass",
        )

        if DO_DIAG_PLOT_ZEQ_VS_MASS:
            plot_z_eq_vs_param(
                folder="diagnostics",
                xvals=m_vals_g,
                z_eq_m=z_m,
                xlabel="mass [g]",
                fname="z_eq_vs_mass_g.png",
            )

    if DO_CHI_SCAN:
        print("\n--- scan: kx/kx0 vs chi scale factor ---")
        s_vals, kx_s, z_s, fx_s = scan_kx_vs_chi_scale(
            spline_U0, spline_U0_d1, spline_U0_d2, spline_kx_mag,
            z_lo, z_hi,
            chi_scale_min=0.8, chi_scale_max=1.4, n_chi=31,
            mass=mass_base, g=g_base,
            n_dense_derivative=1000,
        )
        save_scan_1d_xmode(
            folder="scan_chi_xmode",
            file_tag="chi_scale",
            param_header="chi_scale [1]",
            param_values=s_vals,
            kx_values=kx_s,
            z_eq_values=z_s,
            fx_values=fx_s,
            kx0=kx0,
            xlabel=r"Susceptibility scale factor $s$",
            title=r"Fractional x-mode spring constant $k_x/k_{x0}$ vs $\chi$ scale factor $s$",
        )
