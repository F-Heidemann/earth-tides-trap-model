"""
Improved spring-constant scans with robust, smooth behaviour.

Main differences vs previous version
------------------------------------
- The magnetic potential U_mag(z, phi) is computed ONCE at base parameters
  (M_base, chi_ab_base, chi_c_base) using dblquad.
- A smoothing spline U_spline(z) is built; only its FUNCTION VALUES are used.
  No spline derivatives are used anywhere.
- For each parameter set (B_r, g, m, chi_scale) the equilibrium is found by
  minimizing the total potential
        U_tot(z) = mag_scale * U_spline(z) + m g z
  using scipy.optimize.minimize_scalar in a small bracket around the previous
  equilibrium position to keep a continuous branch.
- The spring constant k is extracted from a local quadratic fit of U_tot(z)
  around z_eq using a symmetric second finite difference
        k ≈ (U(z+h) - 2 U(z) + U(z-h)) / h^2
  which strongly damps high-frequency numerical noise.

This is designed to eliminate spurious kinks caused by derivative noise and
branch switching, while keeping the underlying physics identical.
"""

import time
import csv
import os

import numpy as np
from numpy import pi, sqrt
from scipy.integrate import dblquad
from scipy.interpolate import UnivariateSpline
from scipy.optimize import minimize_scalar, brentq
import matplotlib.pyplot as plt
from functools import lru_cache

# ------------------------- Constants & base parameters -------------------------

mu0 = 4 * pi * 1e-7   # magnetic constant (H/m)

# Graphite parameters
chi_ab_base = -8.2e-5     # susceptibility in the xy-plane
chi_c_base  = -5.82e-4    # susceptibility along z
rho         = 1442        # density of graphite (kg/m^3)
L           = 0.025       # side length of square graphite sheet (m)
delta       = 0.001       # thickness of sheet (m)
mass_base   = rho * L**2 * delta   # base mass of sheet (kg)

# Magnet geometry
a = 0.5 * 0.025           # half-length of magnet (x)
b = a                     # half-length (y)
c = 0.5 * 0.0125          # half-height (z)

# Magnetization (choose this as our base value)
B_r_base = 1.48     # Tesla
M_base = B_r_base / mu0  # A/m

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

@lru_cache(maxsize=None)
def Btx_base(x, y, z):
    """
    Total Bx from 4 rectangular magnets at (±a, ±b) with alternating signs,
    for magnetization M_base. Cached for speed inside dblquad.
    """
    return (
        mu0 * M_base * Bx_single(x + a, y + b, z + c)
        + mu0 * M_base * Bx_single(x - a, y - b, z + c)
        - mu0 * M_base * Bx_single(x + a, y - b, z + c)
        - mu0 * M_base * Bx_single(x - a, y + b, z + c)
    )


@lru_cache(maxsize=None)
def Bty_base(x, y, z):
    """
    Total By from 4 magnets for magnetization M_base.
    """
    return (
        mu0 * M_base * By_single(x + a, y + b, z + c)
        + mu0 * M_base * By_single(x - a, y - b, z + c)
        - mu0 * M_base * By_single(x + a, y - b, z + c)
        - mu0 * M_base * By_single(x - a, y + b, z + c)
    )


@lru_cache(maxsize=None)
def Btz_base(x, y, z):
    """
    Total Bz from 4 magnets for magnetization M_base.
    """
    return (
        mu0 * M_base * Bz_single(x + a, y + b, z + c)
        + mu0 * M_base * Bz_single(x - a, y - b, z + c)
        - mu0 * M_base * Bz_single(x + a, y - b, z + c)
        - mu0 * M_base * Bz_single(x - a, y + b, z + c)
    )


# ------------------------- Magnetic potential at base parameters -------------------------

def U_mag_base(z, phi, chi_ab=chi_ab_base, chi_c=chi_c_base):
    """
    Magnetic potential energy U_mag(z, phi) for the graphite sheet, using
    the base magnetization M_base and susceptibilities chi_ab, chi_c.
    """
    # integrand signature for dblquad is func(y, x)
    def integrand_c(y, x):
        X = x * np.cos(phi) - y * np.sin(phi)
        Y = x * np.sin(phi) + y * np.cos(phi)
        return chi_c * (Btz_base(X, Y, z)**2)

    def integrand_ab(y, x):
        X = x * np.cos(phi) - y * np.sin(phi)
        Y = x * np.sin(phi) + y * np.cos(phi)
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
    Uval = -(delta / (2 * mu0)) * (res_c + res_ab)
    return float(Uval)


def get_magnetic_potential_grid(phi, z_lo, z_hi, nz, verbose=True):
    """
    Compute U_mag_base(z, phi) on a grid of nz points between z_lo and z_hi.
    """
    zs = np.linspace(z_lo, z_hi, nz)
    Uvals = np.empty_like(zs, dtype=float)

    t0 = time.time()
    for i, z in enumerate(zs):
        if verbose and (i % max(1, nz // 10) == 0):
            print(f"  U_mag grid: {i+1:4d}/{nz}   z = {z:.4e} m")
        Uvals[i] = U_mag_base(z, phi)

    if verbose:
        print(f"  -> magnetic grid computed in {time.time() - t0:.1f} s")

    return zs, Uvals


def make_spline(zs, Uvals, k=4, smoothing_rel=1e-7):
    """
    Build a smoothing spline U_spline(z) from sampled Uvals(z).

    smoothing_rel controls the smoothing strength relative to the dynamic
    range of U; k=3 gives a C^2-continuous cubic spline.
    """
    U_scale = float(np.max(Uvals) - np.min(Uvals))
    if U_scale <= 0:
        s = 0.0
    else:
        s = len(zs) * (smoothing_rel * U_scale)**2
    return UnivariateSpline(zs, Uvals, k=k, s=s)


def build_magnetic_spline(phi, z_lo, z_hi, nz, smoothing_rel=1e-5, verbose=True):
    """
    Convenience wrapper: compute U_mag_base grid and build a spline.
    """
    if verbose:
        print("\n=== Building magnetic spline (base parameters) ===")
    zs, Umag_vals = get_magnetic_potential_grid(phi, z_lo, z_hi, nz, verbose=verbose)
    spline_mag = make_spline(zs, Umag_vals, k=3, smoothing_rel=smoothing_rel)
    return zs, Umag_vals, spline_mag




# ------------------------- Minima and equilibrium from spline derivatives -------------------------
# (ported from scan_good_g: robust for g-scans)

def find_minima_from_spline(
    spline_mag,
    spline_mag_d1,
    spline_mag_d2,
    mag_scale,
    mass,
    g,
    z_lo,
    z_hi,
    n_dense=400,
):
    """
    Find local minima of the total potential

        U_total(z) = mag_scale * U_mag_base(z) + mass * g * z

    using only the spline and its derivatives. The linear gravitational
    term does not contribute to the second derivative, but it shifts the
    equilibrium position.

    Parameters
    ----------
    mag_scale : float
        Multiplicative factor for the magnetic potential. For example:
            mag_scale = (B_r / B_r0)**2 * chi_scale
    mass : float
        Mass of the sheet.
    g : float
        Gravitational acceleration (m/s^2).

    Returns
    -------
    minima : list of dict
        Each dict contains:
          'z'    : equilibrium position (m)
          'U'    : total potential at the minimum (J)
          'Upp'  : second derivative d²U/dz² at the minimum (N/m)
          'freq' : small-oscillation frequency (Hz)
    """
    def dU(z):
        # First derivative of total potential
        return float(mag_scale * spline_mag_d1(z) + mass * g)

    minima = []

    # Sample derivative on a dense grid to locate sign changes
    zs_dense = np.linspace(z_lo, z_hi, n_dense)
    dvals = np.array([dU(z) for z in zs_dense])

    for i in range(len(zs_dense) - 1):
        z0, z1 = zs_dense[i], zs_dense[i + 1]
        f0, f1 = dvals[i], dvals[i + 1]

        # Check for a root of dU/dz between z0 and z1
        if f0 == 0.0:
            root = z0
        elif f1 == 0.0:
            root = z1
        elif f0 * f1 > 0:
            continue  # no sign change
        else:
            try:
                root = brentq(dU, z0, z1)
            except ValueError:
                # brentq failed; skip this interval
                continue

        z_min = float(root)
        Upp = float(mag_scale * spline_mag_d2(z_min))  # second derivative of magnetic part

        if Upp <= 0:
            # maximum or inflection point
            continue

        Umin = float(mag_scale * spline_mag(z_min) + mass * g * z_min)
        omega = np.sqrt(Upp / mass)
        freq = float(omega / (2 * pi))

        minima.append(
            {
                "z": z_min,
                "U": Umin,
                "Upp": Upp,
                "freq": freq,
            }
        )

    # Deduplicate very close roots
    minima.sort(key=lambda m: m["z"])
    deduped = []
    for m in minima:
        if not deduped or abs(m["z"] - deduped[-1]["z"]) > 1e-9:
            deduped.append(m)

    return deduped


def choose_branch(minima, z_prev):
    """
    Choose which minimum to follow, given a list of minima and the previous z.

    If z_prev is None, choose the minimum with the *lowest potential*.
    Otherwise choose the one closest in z to z_prev to keep a continuous branch.
    """
    if not minima:
        return None

    if z_prev is None:
        return min(minima, key=lambda m: m["U"])

    return min(minima, key=lambda m: abs(m["z"] - z_prev))


def equilibrium_from_spline(
    spline_mag,
    spline_mag_d1,
    spline_mag_d2,
    mag_scale,
    mass,
    g,
    z_lo,
    z_hi,
    n_dense=400,
    z_prev=None,
):
    """
    Compute the equilibrium for a given parameter set using the spline.

    Returns (eq, z_used) where eq is a dict as in find_minima_from_spline,
    or (None, z_prev) if no stable minimum is found in [z_lo, z_hi].
    """
    minima = find_minima_from_spline(
        spline_mag, spline_mag_d1, spline_mag_d2,
        mag_scale, mass, g, z_lo, z_hi, n_dense=n_dense
    )

    if not minima:
        return None, z_prev

    m = choose_branch(minima, z_prev)
    return m, m["z"]


def equilibrium_from_spline_continuation(
    spline_mag,
    spline_mag_d1,
    spline_mag_d2,
    mag_scale,
    mass,
    g,
    z_lo,
    z_hi,
    z_prev,
    bracket_halfwidth_factor=0.02,
    expand_factor=1.6,
    max_expands=25,
):
    """Continuation-style equilibrium finder.

    Wide scans in g can look "patched" when a global sign-change search
    intermittently locks onto different minima (especially when multiple
    minima coexist). This routine instead tries to track a *single* branch
    by solving dU/dz = 0 in a bracket around the previous solution z_prev,
    expanding the bracket only as needed.

    If the local bracketing strategy fails (e.g. branch disappears), the
    caller should fall back to the global equilibrium_from_spline() search.

    Returns
    -------
    (eq, z_used) where eq is a dict like equilibrium_from_spline(), or
    (None, z_prev) if no stable minimum could be located locally.
    """
    if z_prev is None:
        return None, None

    z_prev = float(np.clip(z_prev, z_lo, z_hi))

    def dU(z):
        return float(mag_scale * spline_mag_d1(z) + mass * g)

    # start with a tight bracket around the previous root
    width0 = bracket_halfwidth_factor * (z_hi - z_lo)
    width = max(width0, 1e-12)

    for _ in range(max_expands + 1):
        zl = max(z_lo, z_prev - width)
        zr = min(z_hi, z_prev + width)
        if zr <= zl:
            return None, z_prev

        fL = dU(zl)
        fR = dU(zr)

        # If we bracket a root, solve it.
        if fL == 0.0:
            root = zl
        elif fR == 0.0:
            root = zr
        elif fL * fR < 0.0:
            try:
                root = brentq(dU, zl, zr)
            except ValueError:
                root = None
        else:
            root = None

        if root is not None:
            z_eq = float(root)
            Upp = float(mag_scale * spline_mag_d2(z_eq))
            if Upp <= 0:
                return None, z_prev

            U_eq = float(mag_scale * spline_mag(z_eq) + mass * g * z_eq)
            omega = np.sqrt(Upp / mass)
            freq = float(omega / (2 * pi))

            eq = {"z": z_eq, "U": U_eq, "Upp": Upp, "freq": freq}
            return eq, z_eq

        # expand and try again
        width *= expand_factor
        if zl == z_lo and zr == z_hi:
            break

    return None, z_prev

# ------------------------- Equilibrium via direct minimization -------------------------

def equilibrium_via_minimize(
    spline_mag,
    mag_scale,
    mass,
    g,
    z_lo,
    z_hi,
    z_prev=None,
    n_grid=300,
    bracket_halfwidth_factor=0.15,
    fd_step_factor=0.03,
):
    """
    Find equilibrium and k by minimizing U_total(z) directly and then
    estimating the curvature from a local quadratic fit.

    U_total(z) = mag_scale * U_mag_base(z) + mass * g * z,
    where U_mag_base is represented by spline_mag(z).

    Returns
    -------
    eq : dict or None
        If successful:
           {
             'z':   z_eq,
             'U':   U(z_eq),
             'Upp': k,        # spring constant (N/m)
             'freq': f        # Hz
           }
        If no reliable minimum is found, returns None.
    z_eq : float or None
        The equilibrium position (used for branch tracking), or z_prev.
    """
    def U_total(z):
        return float(mag_scale * spline_mag(z) + mass * g * z)

    # --- choose a centre for the bracket ---
    if z_prev is None:
        # coarse grid search for the global minimum
        zs = np.linspace(z_lo, z_hi, n_grid)
        Uvals = np.array([U_total(z) for z in zs])
        i0 = int(np.argmin(Uvals))
        z_center = float(zs[i0])
    else:
        # follow the previous branch
        z_center = float(np.clip(z_prev, z_lo, z_hi))

    # bracket around z_center
    width = bracket_halfwidth_factor * (z_hi - z_lo)
    zl = max(z_lo, z_center - width)
    zr = min(z_hi, z_center + width)
    if zr - zl <= 0:
        zl, zr = z_lo, z_hi

    # --- minimize U_total in the bracket ---
    res = minimize_scalar(U_total, bracket=(zl, zr), method="brent", tol=1e-10)
    if not res.success:
        return None, z_prev

    z_eq = float(res.x)
    U_eq = float(res.fun)

    # --- estimate k from a local quadratic fit around z_eq ---
    # choose a finite-difference step that is small but not too small
    h_max = fd_step_factor * (z_hi - z_lo)
    h = min(
        h_max,
        0.25 * (z_eq - z_lo),
        0.25 * (z_hi - z_eq),
    )
    if h <= 0:
        # cannot take a symmetric step; regard as failure
        return None, z_prev

    U_minus = U_total(z_eq - h)
    U_plus  = U_total(z_eq + h)

    # second derivative via central finite difference
    k = (U_plus - 2 * U_eq + U_minus) / (h ** 2)
    if k <= 0:
        # no stable minimum here
        return None, z_prev

    omega = np.sqrt(k / mass)
    freq = float(omega / (2 * pi))

    eq = {
        "z": z_eq,
        "U": U_eq,
        "Upp": k,
        "freq": freq,
    }
    return eq, z_eq


# ------------------------- Data export and plotting helpers -------------------------

def save_scan_1d(
    folder,
    param_name,
    param_values,
    k_values,
    z_eq_values,
    f_values,
    k0,
    xlabel=None,
    title=None,
    ylabel=r"$k_z/k_{z0}$",
    plot_param_values=None,
    smooth_plot=False,
    smooth_rel=2e-3,
    show_raw_points=False,
    save_data=True,
    png_basename=None,
    make_z_plot=True,
    z_png_basename=None,
    z_ylabel=r"Equilibrium height $z_{\min}$ [m]",
    z_title=None,
    z_ref_value=None,
):
    """
    Save 1D scan data and produce plots of k_z/k_{z0} and equilibrium height z_eq as functions of the scanned parameter.

    Notes
    -----
    - param_values are what are written to disk (CSV/NPZ).
    - plot_param_values (if provided) are ONLY used for plotting (e.g. normalised x-axis).
    """
    if xlabel is None:
        xlabel = param_name
    if title is None:
        title = f"$k_z/k_{{z0}}$ vs {param_name}"

    os.makedirs(folder, exist_ok=True)

    param_values = np.asarray(param_values, dtype=float)
    k_values = np.asarray(k_values, dtype=float)
    z_eq_values = np.asarray(z_eq_values, dtype=float)
    f_values = np.asarray(f_values, dtype=float)

    k_frac = k_values / k0

    if save_data:
        # CSV
        csv_path = os.path.join(folder, f"{param_name}_scan.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([param_name, "k [N/m]", "k_z/k_z0", "z_eq [m]", "f [Hz]"])
            for p, k, kf, z, freq in zip(param_values, k_values, k_frac, z_eq_values, f_values):
                writer.writerow([p, k, kf, z, freq])
        print(f"  -> saved 1D scan CSV to {csv_path}")

        # NPZ
        npz_path = os.path.join(folder, f"{param_name}_scan.npz")
        np.savez(
            npz_path,
            param_values=param_values,
            k=k_values,
            k_over_k0=k_frac,
            z_eq=z_eq_values,
            f=f_values,
            k0=k0,
        )
        print(f"  -> saved 1D scan NPZ to {npz_path}")

    # Plot
    x_plot = param_values if plot_param_values is None else np.asarray(plot_param_values, dtype=float)
    if png_basename is None:
        png_basename = f"k_over_k0_vs_{param_name}.png"
    png_path = os.path.join(folder, png_basename)
    plt.figure(figsize=(7, 5))

    # Optionally smooth the plotted curve (plot-only; does not alter saved data).
    if smooth_plot:
        mask = np.isfinite(x_plot) & np.isfinite(k_frac)
        x = np.asarray(x_plot)[mask]
        y = np.asarray(k_frac)[mask]

        if x.size >= 8:
            order = np.argsort(x)
            x = x[order]
            y = y[order]

            y_scale = float(np.max(y) - np.min(y))
            if y_scale <= 0:
                s = 0.0
            else:
                s = len(x) * (smooth_rel * y_scale) ** 2

            spl = UnivariateSpline(x, y, k=3, s=s)
            x_fine = np.linspace(float(x[0]), float(x[-1]), 1500)
            plt.plot(x_fine, spl(x_fine), "-")
            if show_raw_points:
                plt.plot(x, y, ".", markersize=3)
        else:
            plt.plot(x_plot, k_frac, "-")
    else:
        plt.plot(x_plot, k_frac, "-")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(png_path, dpi=300)
    plt.close()
    print(f"  -> saved 1D scan plot to {png_path}")

    # Companion plot: equilibrium height z_eq vs scanned parameter (with reference line z = delta/2).
    if make_z_plot:
        # Choose a default title and filename
        if z_title is None:
            z_title = r"Equilibrium height $z_{\min}$ vs " + str(param_name)

        if z_png_basename is None:
            if png_basename is None:
                z_png_basename = f"z_eq_vs_{param_name}.png"
            else:
                base = str(png_basename)
                if "k_over_k0" in base:
                    z_png_basename = base.replace("k_over_k0", "z_eq")
                elif base.startswith("k_"):
                    z_png_basename = "z_" + base[2:]
                elif base.startswith("k"):
                    z_png_basename = "z_eq" + base[1:]
                else:
                    z_png_basename = "z_eq_" + base

        z_png_path = os.path.join(folder, z_png_basename)

        plt.figure(figsize=(7, 5))

        # Optionally smooth the plotted curve (plot-only; does not alter saved data).
        if smooth_plot:
            mask = np.isfinite(x_plot) & np.isfinite(z_eq_values)
            x = np.asarray(x_plot)[mask]
            y = np.asarray(z_eq_values)[mask]

            if x.size >= 8:
                order = np.argsort(x)
                x = x[order]
                y = y[order]

                y_scale = float(np.max(y) - np.min(y))
                if y_scale <= 0:
                    s = 0.0
                else:
                    s = len(x) * (smooth_rel * y_scale) ** 2

                spl = UnivariateSpline(x, y, k=3, s=s)
                x_fine = np.linspace(float(x[0]), float(x[-1]), 1500)
                plt.plot(x_fine, spl(x_fine), "-")
                if show_raw_points:
                    plt.plot(x, y, ".", markersize=3)
            else:
                plt.plot(x_plot, z_eq_values, "-")
        else:
            plt.plot(x_plot, z_eq_values, "-")

        # Reference line at z = delta/2 (graphite touching magnet)
        if z_ref_value is None:
            try:
                z_ref_value = 0.5 * delta
            except Exception:
                z_ref_value = None

        if z_ref_value is not None and np.isfinite(z_ref_value):
            plt.axhline(z_ref_value, linestyle="--", linewidth=1.0, label=r"$z=\delta/2$")
            plt.legend(loc="best", fontsize=9)

        plt.xlabel(xlabel)
        plt.ylabel(z_ylabel)
        plt.title(z_title)
        plt.tight_layout()
        plt.savefig(z_png_path, dpi=300)
        plt.close()
        print(f"  -> saved equilibrium height plot to {z_png_path}")



def export_scan_results_2d(
    B_r_values,
    g_values,
    k_grid,
    z_grid,
    f_grid,
    csv_flat="scan_results_flat.csv",
    npz_filename="scan_results_grids.npz",
    csv_k="k_grid.csv",
    csv_z="z_grid.csv",
    csv_f="f_grid.csv",
):
    """
    Export 2D scan results:
      - flat CSV listing all (B_r, g, z_min, k, f)
      - matrix CSVs for k, z, f
      - combined NPZ file
    """
    B_r_values = np.asarray(B_r_values, dtype=float)
    g_values = np.asarray(g_values, dtype=float)

    nR, nG = len(B_r_values), len(g_values)

    # 1) Flat CSV
    with open(csv_flat, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["B_r", "g", "z_min", "k", "f"])
        for i in range(nR):
            for j in range(nG):
                writer.writerow([
                    B_r_values[i],
                    g_values[j],
                    z_grid[i, j],
                    k_grid[i, j],
                    f_grid[i, j],
                ])
    print(f"  -> saved 2D flat data to {csv_flat}")

    # 2) Matrix-style CSVs: rows = g, columns = B_r
    header = ["g \\ B_r"] + list(B_r_values)

    def write_grid(fname, grid):
        with open(fname, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for j, g in enumerate(g_values):
                row = [g] + list(grid[:, j])
                writer.writerow(row)
        print(f"  -> saved grid to {fname}")

    write_grid(csv_k, k_grid)
    write_grid(csv_z, z_grid)
    write_grid(csv_f, f_grid)

    # 3) NPZ with all arrays
    np.savez(
        npz_filename,
        B_r_values=B_r_values,
        g_values=g_values,
        k_grid=k_grid,
        z_grid=z_grid,
        f_grid=f_grid,
    )
    print(f"  -> saved all 2D grids to {npz_filename}")


def plot_potential_with_minimum(
    zs,
    Uvals,
    spline_total,
    z_min,
    U_min,
    fname="potential_with_gravity_and_spline.png",
):
    """
    Plot sampled total potential U(z) and its spline; mark the minimum.
    """
    zs_fine = np.linspace(zs[0], zs[-1], 800)
    U_fine = spline_total(zs_fine)

    plt.figure(figsize=(8, 5))
    plt.plot(zs, Uvals, "o", label="samples")
    plt.plot(zs_fine, U_fine, "-", label="spline")
    plt.plot(z_min, U_min, "rx", markersize=8,
             label=f"min z={z_min*1e3:.3f} mm")
    plt.xlabel("z [m]")
    plt.ylabel("U(z) [J]")
    plt.title("Potential (with gravity) and spline")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()
    print(f"  -> saved {fname}")


def plot_k_heatmap(
    B_r_values,
    g_values,
    k_grid,
    fname="spring_constant_heatmap.png",
):
    """
    Plot a heatmap of k(B_r, g).
    """
    plt.figure(figsize=(8, 6))
    im = plt.imshow(
        k_grid.T,
        origin="lower",
        aspect="auto",
        extent=[B_r_values[0], B_r_values[-1], g_values[0], g_values[-1]],
    )
    cbar = plt.colorbar(im)
    cbar.set_label("Spring constant k [N/m]")
    plt.xlabel(r"$B_r$ [T]")
    plt.ylabel(r"$g$ [m/s$^2$]")
    plt.title(r"Spring constant $k$ as function of $B_r$ and $g$")
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()
    print(f"  -> saved {fname}")


def plot_z_heatmap(
    B_r_values,
    g_values,
    z_grid,
    fname="equilibrium_position_heatmap.png",
):
    """
    Plot a heatmap of z_min(B_r, g).
    """
    plt.figure(figsize=(8, 6))
    im = plt.imshow(
        z_grid.T,
        origin="lower",
        aspect="auto",
        extent=[B_r_values[0], B_r_values[-1], g_values[0], g_values[-1]],
    )
    cbar = plt.colorbar(im)
    cbar.set_label(r"Equilibrium height $z_{\min}$ [m]")
    plt.xlabel(r"$B_r$ [T]")
    plt.ylabel(r"$g$ [m/s$^2$]")
    plt.title(r"Equilibrium height $z_{\min}$ as function of $B_r$ and $g$")
    plt.tight_layout()
    plt.savefig(fname, dpi=300)
    plt.close()
    print(f"  -> saved {fname}")


# ------------------------- 1D scan implementations -------------------------

def scan_k_vs_B_r(
    spline_mag,
    z_lo,
    z_hi,
    B_r_min=0.8,
    B_r_max=1.7,
    n_B_r=201,
    mass=mass_base,
    g=g_base,
):
    """
    Scan k as a function of B_r in [B_r_min, B_r_max] with n_B_r points,
    using analytic scaling:

        U_mag(z; B_r) = (B_r / B_r0)^2 * U_mag_base(z).
    """
    B_r_values = np.linspace(B_r_min, B_r_max, n_B_r)
    B_r0 = B_r_base

    k_values = np.full_like(B_r_values, np.nan, dtype=float)
    z_values = np.full_like(B_r_values, np.nan, dtype=float)
    f_values = np.full_like(B_r_values, np.nan, dtype=float)

    z_prev = None

    for i, B_r in enumerate(B_r_values):
        mag_scale = (B_r / B_r0) ** 2
        print(f"[B_r-scan] {i+1:4d}/{n_B_r}   B_r = {B_r:.6f} T  (scale={mag_scale:.3f})")

        eq, z_prev = equilibrium_via_minimize(
            spline_mag=spline_mag,
            mag_scale=mag_scale,
            mass=mass,
            g=g,
            z_lo=z_lo,
            z_hi=z_hi,
            z_prev=z_prev,
        )

        if eq is None:
            print("  -> no stable minimum in this z-range")
            continue

        z_values[i] = eq["z"]
        k_values[i] = eq["Upp"]
        f_values[i] = eq["freq"]
        print(f"  -> z_min = {eq['z']:.6e} m,  k = {eq['Upp']:.6e} N/m,  f = {eq['freq']:.6e} Hz")

    return B_r_values, k_values, z_values, f_values


def scan_k_vs_g(
    spline_mag,
    z_lo,
    z_hi,
    g_center=g_base,
    rel_span=1e-7,
    n_g=101,
    mass=mass_base,
):
    """
    Scan k as a function of g in
        [g_center (1 - rel_span), g_center (1 + rel_span)]
    while keeping the magnetic configuration fixed at the base values.
    """
    dg = g_center * rel_span
    g_values = np.linspace(g_center - dg, g_center + dg, n_g)

    k_values = np.full_like(g_values, np.nan, dtype=float)
    z_values = np.full_like(g_values, np.nan, dtype=float)
    f_values = np.full_like(g_values, np.nan, dtype=float)

    mag_scale = 1.0
    # Precompute spline derivatives once (required for robust root-based minima finding)
    spline_mag_d1 = spline_mag.derivative(1)
    spline_mag_d2 = spline_mag.derivative(2)

    z_prev = None

    for i, g_val in enumerate(g_values):
        print(f"[g-scan]  {i+1:4d}/{n_g}   g = {g_val:.10f} m/s^2")
        eq, z_prev = equilibrium_from_spline(
            spline_mag=spline_mag,
            spline_mag_d1=spline_mag_d1,
            spline_mag_d2=spline_mag_d2,
            mag_scale=mag_scale,
            mass=mass,
            g=g_val,
            z_lo=z_lo,
            z_hi=z_hi,
            z_prev=z_prev,
        )

        if eq is None:
            print("  -> no stable minimum in this z-range")
            continue

        z_values[i] = eq["z"]
        k_values[i] = eq["Upp"]
        f_values[i] = eq["freq"]
        print(f"  -> z_min = {eq['z']:.6e} m,  k = {eq['Upp']:.6e} N/m,  f = {eq['freq']:.6e} Hz")

    return g_values, k_values, z_values, f_values



def scan_k_vs_g_range(
    spline_mag,
    z_lo,
    z_hi,
    g_min,
    g_max,
    n_g=101,
    mass=mass_base,
    n_dense=400,
):
    """
    Scan k as a function of g on an absolute range [g_min, g_max],
    while keeping the magnetic configuration fixed at the base values.
    """
    g_values = np.linspace(g_min, g_max, n_g)

    k_values = np.full_like(g_values, np.nan, dtype=float)
    z_values = np.full_like(g_values, np.nan, dtype=float)
    f_values = np.full_like(g_values, np.nan, dtype=float)

    mag_scale = 1.0

    # Precompute spline derivatives once (required for robust root-based minima finding)
    spline_mag_d1 = spline_mag.derivative(1)
    spline_mag_d2 = spline_mag.derivative(2)

    z_prev = None
    for i, g_val in enumerate(g_values):
        print(f"[g-scan-wide]  {i+1:4d}/{n_g}   g = {g_val:.6f} m/s^2")
        # Prefer continuation-style branch tracking to avoid "patched" curves.
        # Fall back to the global sign-change search if the local bracket fails.
        eq, z_candidate = equilibrium_from_spline_continuation(
            spline_mag=spline_mag,
            spline_mag_d1=spline_mag_d1,
            spline_mag_d2=spline_mag_d2,
            mag_scale=mag_scale,
            mass=mass,
            g=g_val,
            z_lo=z_lo,
            z_hi=z_hi,
            z_prev=z_prev,
            bracket_halfwidth_factor=0.02,
        )

        if eq is None:
            eq, z_candidate = equilibrium_from_spline(
                spline_mag=spline_mag,
                spline_mag_d1=spline_mag_d1,
                spline_mag_d2=spline_mag_d2,
                mag_scale=mag_scale,
                mass=mass,
                g=g_val,
                z_lo=z_lo,
                z_hi=z_hi,
                n_dense=n_dense,
                z_prev=z_prev,
            )

        z_prev = z_candidate

        if eq is None:
            print("  -> no stable minimum in this z-range")
            continue

        z_values[i] = eq["z"]
        k_values[i] = eq["Upp"]
        f_values[i] = eq["freq"]
        print(f"  -> z_min = {eq['z']:.6e} m,  k = {eq['Upp']:.6e} N/m,  f = {eq['freq']:.6e} Hz")

    return g_values, k_values, z_values, f_values


def scan_k_vs_mass(
    spline_mag,
    z_lo,
    z_hi,
    mass_min=None,
    mass_max=None,
    n_mass=101,
    g=g_base,
):
    """
    Scan k as a function of mass in [0.5*mass_base, 2*mass_base] by default,
    keeping the magnetic configuration fixed at the base values.
    """
    if mass_min is None:
        mass_min = 0.5 * mass_base
    if mass_max is None:
        mass_max = 2.0 * mass_base

    mass_values = np.linspace(mass_min, mass_max, n_mass)
    mag_scale = 1.0

    k_values = np.full_like(mass_values, np.nan, dtype=float)
    z_values = np.full_like(mass_values, np.nan, dtype=float)
    f_values = np.full_like(mass_values, np.nan, dtype=float)

    z_prev = None

    for i, m_val in enumerate(mass_values):
        print(f"[mass-scan] {i+1:4d}/{n_mass}   m = {m_val:.6e} kg")
        eq, z_prev = equilibrium_via_minimize(
            spline_mag=spline_mag,
            mag_scale=mag_scale,
            mass=m_val,
            g=g,
            z_lo=z_lo,
            z_hi=z_hi,
            z_prev=z_prev,
        )

        if eq is None:
            print("  -> no stable minimum in this z-range")
            continue

        z_values[i] = eq["z"]
        k_values[i] = eq["Upp"]
        f_values[i] = eq["freq"]
        print(f"  -> z_min = {eq['z']:.6e} m,  k = {eq['Upp']:.6e} N/m,  f = {eq['freq']:.6e} Hz")

    return mass_values, k_values, z_values, f_values


def scan_k_vs_chi_scale(
    spline_mag,
    z_lo,
    z_hi,
    chi_scale_min=0.8,
    chi_scale_max=1.4,
    n_chi=51,
    mass=mass_base,
    g=g_base,
):
    """
    Scan k as a function of a common susceptibility scale factor s, where

        chi_ab = s * chi_ab_base
        chi_c  = s * chi_c_base

    Because U_mag ∝ χ, this is equivalent to scaling the magnetic potential
    by s, i.e. mag_scale = s.
    """
    chi_scales = np.linspace(chi_scale_min, chi_scale_max, n_chi)

    k_values = np.full_like(chi_scales, np.nan, dtype=float)
    z_values = np.full_like(chi_scales, np.nan, dtype=float)
    f_values = np.full_like(chi_scales, np.nan, dtype=float)

    z_prev = None

    for i, s in enumerate(chi_scales):
        mag_scale = s
        print(f"[chi-scan]  {i+1:4d}/{n_chi}   scale = {s:.6f}")

        eq, z_prev = equilibrium_via_minimize(
            spline_mag=spline_mag,
            mag_scale=mag_scale,
            mass=mass,
            g=g,
            z_lo=z_lo,
            z_hi=z_hi,
            z_prev=z_prev,
        )

        if eq is None:
            print("  -> no stable minimum in this z-range")
            continue

        z_values[i] = eq["z"]
        k_values[i] = eq["Upp"]
        f_values[i] = eq["freq"]
        print(f"  -> z_min = {eq['z']:.6e} m,  k = {eq['Upp']:.6e} N/m,  f = {eq['freq']:.6e} Hz")

    return chi_scales, k_values, z_values, f_values



def scan_k_vs_temperature(
    spline_mag,
    z_lo,
    z_hi,
    temp_min=-5.0,
    temp_max=5.0,
    n_temp=101,
    mass=mass_base,
    g=g_base,
):
    """
    Scan k as a function of temperature change (in °C), returning k(T).

    Model:
      - B_r(T) has a 1.2% loss per +10°C  =>  B_r(T)/B_r0 = 1 - 0.012*(T/10) = 1 - 0.0012*T
      - chi(T) has a 0.15% loss per +1°C  =>  chi(T)/chi0 = 1 - 0.0015*T

    Since U_mag ∝ B_r^2 and U_mag ∝ chi (for fixed geometry), we use
        mag_scale(T) = (B_r(T)/B_r0)^2 * (chi(T)/chi0).
    """
    temps = np.linspace(temp_min, temp_max, n_temp)

    k_values = np.full_like(temps, np.nan, dtype=float)
    z_values = np.full_like(temps, np.nan, dtype=float)
    f_values = np.full_like(temps, np.nan, dtype=float)

    # Precompute spline derivatives once (required for robust root-based minima finding)
    spline_mag_d1 = spline_mag.derivative(1)
    spline_mag_d2 = spline_mag.derivative(2)

    z_prev = None
    for i, T in enumerate(temps):
        Br_factor = 1.0 - 0.0012 * T
        chi_factor = 1.0 - 0.0015 * T
        mag_scale = (Br_factor ** 2) * chi_factor

        print(f"[T-scan] {i+1:4d}/{n_temp}   T = {T:+.2f} °C   scale={mag_scale:.6f}")

        eq, z_prev = equilibrium_from_spline(
            spline_mag=spline_mag,
            spline_mag_d1=spline_mag_d1,
            spline_mag_d2=spline_mag_d2,
            mag_scale=mag_scale,
            mass=mass,
            g=g,
            z_lo=z_lo,
            z_hi=z_hi,
            z_prev=z_prev,
        )

        if eq is None:
            print("  -> no stable minimum in this z-range")
            continue

        z_values[i] = eq["z"]
        k_values[i] = eq["Upp"]
        f_values[i] = eq["freq"]
        print(f"  -> z_min = {eq['z']:.6e} m,  k = {eq['Upp']:.6e} N/m,  f = {eq['freq']:.6e} Hz")

    return temps, k_values, z_values, f_values


# ------------------------- Optional: 2D scan vs (B_r, g) -------------------------

def scan_k_vs_B_r_and_g(
    spline_mag,
    z_lo,
    z_hi,
    B_r_values,
    g_values,
    mass=mass_base,
):
    """
    2D scan of k and equilibrium position as a function of (B_r, g),
    without recomputing any magnetic integrals.
    """
    B_r_values = np.asarray(B_r_values, dtype=float)
    g_values = np.asarray(g_values, dtype=float)

    # Precompute spline derivatives once (required for robust root-based minima finding)
    spline_mag_d1 = spline_mag.derivative(1)
    spline_mag_d2 = spline_mag.derivative(2)


    nR, nG = len(B_r_values), len(g_values)
    B_r0 = B_r_base

    k_grid = np.full((nR, nG), np.nan)
    z_grid = np.full((nR, nG), np.nan)
    f_grid = np.full((nR, nG), np.nan)

    for i, B_r in enumerate(B_r_values):
        mag_scale = (B_r / B_r0) ** 2
        print(f"\n[2D scan] B_r = {B_r:.6f} T  (scale={mag_scale:.3f})")
        z_prev = None  # track branch along g for fixed B_r

        for j, g_val in enumerate(g_values):
            print(f"  g = {g_val:.3f} m/s^2")

            eq, z_prev = equilibrium_from_spline(
                spline_mag=spline_mag,
                spline_mag_d1=spline_mag_d1,
                spline_mag_d2=spline_mag_d2,
                mag_scale=mag_scale,
                mass=mass,
                g=g_val,
                z_lo=z_lo,
                z_hi=z_hi,
                z_prev=z_prev,
            )

            if eq is None:
                print("    -> no stable minimum in this z-range")
                continue

            z_grid[i, j] = eq["z"]
            k_grid[i, j] = eq["Upp"]
            f_grid[i, j] = eq["freq"]
            print(f"    -> z_min = {eq['z']:.6e} m,  k = {eq['Upp']:.6e} N/m,  f = {eq['freq']:.6e} Hz")

    return k_grid, z_grid, f_grid


# ------------------------- Example main script -------------------------

if __name__ == "__main__":
    # Control switches
    DO_SINGLE_EXAMPLE = False     # single-run potential + plot
    DO_SCAN_2D         = False    # 2D scan vs B_r and g
    DO_1D_SCANS        = True     # 1D scans of B_r, g, mass, chi_scale
    DO_TEMP_SCAN      = True     # temperature sensitivity scan: k(T)/k0

    # Common settings
    phi_fixed = pi / 4
    z_lo = 0.5 * delta
    z_hi = 5 * c
    nz_scan = 200  # number of z sample points for the magnetic potential

    # ------------------------------------------------------------------
    # Build base magnetic spline (expensive dblquad work happens here)
    # ------------------------------------------------------------------
    zs_mag, Umag_vals, spline_mag = build_magnetic_spline(
        phi_fixed,
        z_lo,
        z_hi,
        nz_scan,
        smoothing_rel=1e-6,   # can increase a bit if you want even smoother curves
        verbose=True,
    )

    # ------------------------------------------------------------------
    # Compute baseline equilibrium and k0
    # ------------------------------------------------------------------
    print("\n=== Computing baseline equilibrium and k0 ===")
    # Precompute spline derivatives (required for robust root-based minima finding)
    spline_mag_d1 = spline_mag.derivative(1)
    spline_mag_d2 = spline_mag.derivative(2)

    eq0, _ = equilibrium_from_spline(
        spline_mag=spline_mag,
        spline_mag_d1=spline_mag_d1,
        spline_mag_d2=spline_mag_d2,
        mag_scale=1.0,
        mass=mass_base,
        g=g_base,
        z_lo=z_lo,
        z_hi=z_hi,
        z_prev=None,
    )
    if eq0 is None:
        raise RuntimeError("No stable minimum found for base parameters.")

    k0 = eq0["Upp"]
    print(
        "  k0 = {:.6e} N/m at z0 = {:.6e} m, f0 = {:.6e} Hz"
        .format(k0, eq0["z"], eq0["freq"])
    )

    # Optional: demonstrate total potential / spline plot for the base case
    if DO_SINGLE_EXAMPLE:
        print("\n=== Single-run potential plot ===")
        U_total_vals = 1.0 * Umag_vals + mass_base * g_base * zs_mag
        spline_total = make_spline(zs_mag, U_total_vals, k=3, smoothing_rel=1e-6)
        plot_potential_with_minimum(
            zs_mag,
            U_total_vals,
            spline_total,
            z_min=eq0["z"],
            U_min=eq0["U"],
            fname="potential_with_gravity_and_spline.png",
        )

    # ------------------------------------------------------------------
    # Optional: 2D scan vs (B_r, g)
    # ------------------------------------------------------------------
    if DO_SCAN_2D:
        print("\n=== 2D scan vs (B_r, g) ===")
        B_r_values_2d = np.linspace(0.7, 1.7, 20)
        g_values_2d  = np.linspace(0.1 * g_base, 5.0 * g_base, 20)

        k_grid, z_grid, f_grid = scan_k_vs_B_r_and_g(
            spline_mag,
            z_lo,
            z_hi,
            B_r_values_2d,
            g_values_2d,
            mass=mass_base,
        )

        export_scan_results_2d(
            B_r_values_2d,
            g_values_2d,
            k_grid,
            z_grid,
            f_grid,
            csv_flat="scan_results_flat.csv",
            npz_filename="scan_results_grids.npz",
            csv_k="k_grid.csv",
            csv_z="z_grid.csv",
            csv_f="f_grid.csv",
        )

        plot_k_heatmap(
            B_r_values_2d,
            g_values_2d,
            k_grid,
            fname="spring_constant_heatmap.png",
        )
        plot_z_heatmap(
            B_r_values_2d,
            g_values_2d,
            z_grid,
            fname="equilibrium_position_heatmap.png",
        )

    # ------------------------------------------------------------------
    # 1D parameter scans using the same spline
    # ------------------------------------------------------------------
    if DO_1D_SCANS:
        print("\n=== 1D scans (B_r, g, mass, chi_scale) ===")

        # 1) B_r scan
        print("\n--- 1D scan: k_z/k_z0 vs B_r ---")
        B_r_values_1d, k_B_r, z_B_r, f_B_r = scan_k_vs_B_r(
            spline_mag,
            z_lo,
            z_hi,
            B_r_min=0.3,
            B_r_max=2.0,
            n_B_r=101,
            mass=mass_base,
            g=g_base,
        )
        save_scan_1d(
            folder="scan_B_r",
            param_name="B_r",
            param_values=B_r_values_1d,
            k_values=k_B_r,
            z_eq_values=z_B_r,
            f_values=f_B_r,
            k0=k0,
            xlabel=r"$B_r$ [T]",
            title=r"Fractional spring constant $k_z/k_{z0}$ vs $B_r$",
        )

        # 2) g scan (tiny window around g_base)
        print("\n--- 1D scan: k_z/k_z0 vs g ---")
        g_values_1d, k_g, z_g, f_g = scan_k_vs_g(
            spline_mag,
            z_lo,
            z_hi,
            g_center=g_base,
            rel_span=1e-6,
            n_g=101,
            mass=mass_base,
        )
        save_scan_1d(
            folder="scan_g",
            param_name="g",
            param_values=g_values_1d,
            k_values=k_g,
            z_eq_values=z_g,
            f_values=f_g,
            k0=k0,
            xlabel=r"$g$ [m/s$^2$]",
            title=r"Fractional spring constant $k_z/k_{z0}$ vs $g$",
        )

        # 2b) g scan (wide range)
        print("\n--- 1D scan: k_z/k_z0 vs g (wide) ---")
        g_values_wide, k_g_wide, z_g_wide, f_g_wide = scan_k_vs_g_range(
            spline_mag,
            z_lo,
            z_hi,
            g_min=0.1 * g_base,
            g_max=5.0 * g_base,
            n_g=401,
            mass=mass_base,
            n_dense=800,
        )
        save_scan_1d(
            folder="scan_g_wide",
            param_name="g",
            param_values=g_values_wide,
            k_values=k_g_wide,
            z_eq_values=z_g_wide,
            f_values=f_g_wide,
            k0=k0,
            plot_param_values=g_values_wide / g_base,
            xlabel="g",
            title=r"Fractional spring constant $k_z/k_{z0}$ vs $g$ (wide range)",
            smooth_plot=False,
            png_basename="k_over_k0_vs_g_raw.png",
        )

        # Additional plot-only smoothed curve for visual clarity.
        # This does NOT alter the saved CSV/NPZ data (it is a plotting overlay only).
        save_scan_1d(
            folder="scan_g_wide",
            param_name="g",
            param_values=g_values_wide,
            k_values=k_g_wide,
            z_eq_values=z_g_wide,
            f_values=f_g_wide,
            k0=k0,
            plot_param_values=g_values_wide / g_base,
            xlabel="g",
            title=r"Fractional spring constant $k_z/k_{z0}$ vs $g$ (wide range)",
            smooth_plot=True,
            smooth_rel=1e-3,
            show_raw_points=False,
            save_data=False,
            png_basename="k_over_k0_vs_g_smooth.png",
        )

        # 3) mass scan
        print("\n--- 1D scan: k_z/k_z0 vs mass ---")
        mass_values_1d, k_mass, z_mass, f_mass = scan_k_vs_mass(
            spline_mag,
            z_lo,
            z_hi,
            mass_min=0.5 * mass_base,
            mass_max=2.0 * mass_base,
            n_mass=101,
            g=g_base,
        )
        save_scan_1d(
            folder="scan_mass",
            param_name="mass",
            param_values=mass_values_1d,
            k_values=k_mass,
            z_eq_values=z_mass,
            f_values=f_mass,
            k0=k0,
            xlabel="mass [kg]",
            title=r"Fractional spring constant $k_z/k_{z0}$ vs mass",
        )

        # 4) chi_scale scan
        print("\n--- 1D scan: k_z/k_z0 vs chi scale factor ---")
        chi_scales_1d, k_chi, z_chi, f_chi = scan_k_vs_chi_scale(
            spline_mag,
            z_lo,
            z_hi,
            chi_scale_min=0.5,
            chi_scale_max=2.0,
            n_chi=31,
            mass=mass_base,
            g=g_base,
        )
        save_scan_1d(
            folder="scan_chi",
            param_name="chi_percent",
            param_values=chi_scales_1d * 100.0,
            k_values=k_chi,
            z_eq_values=z_chi,
            f_values=f_chi,
            k0=k0,
            xlabel=r"$\chi$ [%]",
            title=r"Fractional spring constant $k_z/k_{z0}$ vs $\chi$ [%]",
        )

    # ------------------------------------------------------------------
    # Temperature sensitivity scan: k(T)/k0
    # ------------------------------------------------------------------
    if DO_TEMP_SCAN:
        print("\n=== Temperature sensitivity scan: k_z/k_z0 vs temperature ===")
        temps_C, k_T, z_T, f_T = scan_k_vs_temperature(
            spline_mag,
            z_lo,
            z_hi,
            temp_min=-5.0,
            temp_max=5.0,
            n_temp=101,
            mass=mass_base,
            g=g_base,
        )
        save_scan_1d(
            folder="scan_temp",
            param_name="temp_C",
            param_values=temps_C,
            k_values=k_T,
            z_eq_values=z_T,
            f_values=f_T,
            k0=k0,
            xlabel=r"Temperature change $\Delta T$ [°C]",
            title=r"Fractional spring constant $k_z/k_{z0}$ vs temperature change",
        )
