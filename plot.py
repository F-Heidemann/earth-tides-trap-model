#!/usr/bin/env python3
"""
Compact plotting utility for scan outputs.

Supports outputs from:
  (A) scan_modified.py (k_z scans)
      - scan_*/<param>_scan.npz (and .csv)
      - keys: param_values, k_over_k0, z_eq, f, k0
  (B) x-mode variants (k_x scans)
      - scan_*/<tag>_scan_xmode.npz (and .csv)
      - keys: param_values, kx_over_kx0, kz_over_kz0 (optional), z_eq, f, kx0
      - 2D: scan_*/<tag>_kxfrac_vs_kzfrac.npz (smoothed kx–kz trace)

It generates:
  - per-scan 1D plots (same compact style)
  - per-curve 2D kx/kx0 vs kz/kz0 plots (if present)
  - a 3x2 tiled "paper figure" with:
      TL: B_r, TR: chi, ML: temp, MR: kx/kz, BL: g_small, BR: g_wide

Usage (from a directory containing scan_* folders):
  python plot.py --root . --out figures_small
"""

from __future__ import annotations

import sys
sys.dont_write_bytecode = True  # avoid __pycache__ writes in restricted environments

import argparse
import os
import glob
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt


# -----------------------------
# Styling
# -----------------------------
def set_compact_style(font_size: float = 11.0) -> None:
    fs = float(font_size)
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],

        "font.size": fs,
        "axes.labelsize": fs,
        "xtick.labelsize": max(8.0, fs - 1.0),
        "ytick.labelsize": max(8.0, fs - 1.0),
        "legend.fontsize": max(8.0, fs - 1.0),

        "lines.linewidth": 1.8,
        "axes.linewidth": 0.9,

        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,

        # Ensure tight layout behaves well for small panels
        "savefig.bbox": "tight",
        # Small pad prevents right-edge clipping in tight crops.
        "savefig.pad_inches": 0.02,
    })


def save_all_formats(fig: plt.Figure, outbase: Path, dpi: int = 300) -> None:
    outbase.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(str(outbase.with_suffix(f".{ext}")), dpi=dpi, bbox_inches="tight", pad_inches=mpl.rcParams["savefig.pad_inches"])


# -----------------------------
# Axis helpers (minimal whitespace but no clipping)
# -----------------------------
def tight_limits(
    ax: plt.Axes,
    x: np.ndarray,
    y: Optional[np.ndarray] = None,
    xpad_rel: Tuple[float, float] = (0.0, 0.02),
    ypad_rel: Tuple[float, float] = (0.02, 0.10),
    # Do not trim by default: user requested full scan ranges.
    xtrim_hi_rel: float = 0.0,
    min_right_pad_rel: float = 0.01,
) -> None:
    x = np.asarray(x, dtype=float)
    xm = np.isfinite(x)
    if np.any(xm):
        xmin = float(np.min(x[xm]))
        xmax = float(np.max(x[xm]))
        if xmin == xmax:
            eps = 1e-12 if xmin == 0 else 1e-6 * abs(xmin)
            ax.set_xlim(xmin - eps, xmax + eps)
        else:
            xr = xmax - xmin
            xlo = xmin - float(xpad_rel[0]) * xr
            xhi = xmax + float(xpad_rel[1]) * xr

            # Optional: shave off some apparent whitespace on the upper end,
            # but never below (max + minimal right pad).
            xhi = xhi - float(xtrim_hi_rel) * xr
            xhi_min = xmax + float(min_right_pad_rel) * xr
            if xhi < xhi_min:
                xhi = xhi_min
            ax.set_xlim(xlo, xhi)

    if y is not None:
        y = np.asarray(y, dtype=float)
        ym = np.isfinite(y)
        if np.any(ym):
            ymin = float(np.min(y[ym]))
            ymax = float(np.max(y[ym]))
            if ymin == ymax:
                eps = 1e-12 if ymin == 0 else 1e-6 * abs(ymin)
                ax.set_ylim(ymin - eps, ymax + eps)
            else:
                yr = ymax - ymin
                ax.set_ylim(ymin - float(ypad_rel[0]) * yr, ymax + float(ypad_rel[1]) * yr)

    ax.margins(0.0, 0.0)


# -----------------------------
# Loading
# -----------------------------
def _first_existing(patterns: List[str]) -> Optional[Path]:
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if hits:
            return Path(hits[0])
    return None


def find_scan_1d(root: Path, kind: str) -> Optional[Path]:
    """
    kind in {'B_r','chi','temp','g_small','g_wide','mass', ...}
    Returns best matching NPZ path if present.
    """
    r = str(root)
    if kind == "B_r":
        patterns = [
            f"{r}/scan_B_r/*_scan_xmode.npz",
            f"{r}/scan_B_r/*_scan.npz",
            f"{r}/**/*B_r*_scan_xmode.npz",
            f"{r}/**/*B_r*_scan.npz",
        ]
    elif kind == "chi":
        patterns = [
            f"{r}/scan_chi/*_scan_xmode.npz",
            f"{r}/scan_chi/*_scan.npz",
            f"{r}/**/*chi*_scan_xmode.npz",
            f"{r}/**/*chi*_scan.npz",
        ]
    elif kind == "temp":
        patterns = [
            f"{r}/scan_temp/*_scan_xmode.npz",
            f"{r}/scan_temp/*_scan.npz",
            f"{r}/**/*temp*_scan_xmode.npz",
            f"{r}/**/*temp*_scan.npz",
        ]
    elif kind == "g_small":
        patterns = [
            f"{r}/scan_g/*_scan_xmode.npz",
            f"{r}/scan_g/*_scan.npz",
            f"{r}/**/*g_small*_scan_xmode.npz",
            f"{r}/**/*g*_scan_xmode.npz",
            f"{r}/**/*g*_scan.npz",
        ]
    elif kind == "g_wide":
        patterns = [
            f"{r}/scan_g_wide/*_scan_xmode.npz",
            f"{r}/scan_g_wide/*_scan.npz",
            f"{r}/scan_g_wide_xmode/*_scan_xmode.npz",
            f"{r}/**/*g_wide*_scan_xmode.npz",
            f"{r}/**/scan_g_wide*/g*_scan.npz",
        ]
    else:
        patterns = [
            f"{r}/scan_{kind}/*_scan_xmode.npz",
            f"{r}/scan_{kind}/*_scan.npz",
            f"{r}/**/*{kind}*_scan_xmode.npz",
            f"{r}/**/*{kind}*_scan.npz",
        ]
    return _first_existing(patterns)


def load_1d_npz(npz_path: Path) -> Dict[str, np.ndarray]:
    data = np.load(str(npz_path))
    keys = set(data.files)

    x = data["param_values"] if "param_values" in keys else None

    # y: prefer kx_over_kx0 if present, else k_over_k0
    if "kx_over_kx0" in keys:
        y = data["kx_over_kx0"]
        ylabel = r"$k_x/k_{x0}$"
    elif "k_over_k0" in keys:
        y = data["k_over_k0"]
        ylabel = r"$k_z/k_{z0}$"
    elif "k_frac" in keys:
        y = data["k_frac"]
        ylabel = r"$k/k_0$"
    else:
        # fallback: try any obvious
        for cand in ("kz_over_kz0", "kfrac", "k_over_kz0"):
            if cand in keys:
                y = data[cand]
                ylabel = r"$k/k_0$"
                break
        else:
            raise KeyError(f"Could not find fractional k array in {npz_path} (keys: {sorted(keys)})")

    out = {"x": x, "y": y, "ylabel": ylabel}

    # Optional: z_eq
    for zk in ("z_eq", "z"):
        if zk in keys:
            out["z_eq"] = data[zk]
            break

    # Try infer kind from filename for x-label decisions later
    out["npz_path"] = str(npz_path)
    return out


def find_kxkz_2d(root: Path) -> Optional[Path]:
    r = str(root)
    patterns = [
        f"{r}/scan_g_wide_xmode/*kxfrac_vs_kzfrac.npz",
        f"{r}/scan_g_wide/*kxfrac_vs_kzfrac.npz",
        f"{r}/scan_*/**/*kxfrac_vs_kzfrac.npz",
        f"{r}/**/*kxfrac_vs_kzfrac.npz",
    ]
    return _first_existing(patterns)


def load_kxkz_2d(npz_path: Path) -> Dict[str, np.ndarray]:
    d = np.load(str(npz_path))
    keys = set(d.files)

    # Heuristic key mapping
    def pick(cands: List[str]) -> Optional[np.ndarray]:
        for c in cands:
            if c in keys:
                return d[c]
        return None

    x = pick(["kz_over_kz0", "kzfrac", "x", "kz_frac", "kz_smooth", "kzfrac_smooth"])
    y = pick(["kx_over_kx0", "kxfrac", "y", "kx_frac", "kx_smooth", "kxfrac_smooth"])
    if x is None or y is None:
        raise KeyError(f"Could not find kx/kz arrays in {npz_path} (keys: {sorted(keys)})")

    return {"x": np.asarray(x, float), "y": np.asarray(y, float), "npz_path": str(npz_path)}


# -----------------------------
# Plotting primitives
# -----------------------------
def plot_1d_panel(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    xlabel: str,
    ylabel: str,
    ypad_rel: Tuple[float, float] = (0.02, 0.10),
    xlabel_align: str = "center",  # "center" (default), "left"
) -> None:
    ax.plot(x, y, "--")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    # Label alignment: centered for all panels except where explicitly overridden.
    if xlabel_align == "left":
        ax.xaxis.label.set_horizontalalignment("left")
        ax.xaxis.set_label_coords(0.0, -0.08)
    else:
        ax.xaxis.label.set_horizontalalignment("center")

    tight_limits(ax, x, y, ypad_rel=ypad_rel)



def _sorted_xy(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if not np.any(m):
        return x, y
    xs = x[m]
    ys = y[m]
    order = np.argsort(xs)
    return xs[order], ys[order]


# Baseline values of Table I (arXiv:2606.14738) in the units the scans store.
BASE_X = {"B_r": 1.48, "chi": 100.0}


def _infer_base_x(x: np.ndarray) -> float:
    """Infer the intended base value for a scan axis.

    Heuristic:
      - if the scan spans 1.0, use 1.0
      - else use the median (robust to outliers)
    """
    x = np.asarray(x, float)
    m = np.isfinite(x)
    if not np.any(m):
        return 1.0
    xmin = float(np.min(x[m]))
    xmax = float(np.max(x[m]))
    if xmin <= 1.0 <= xmax:
        return 1.0
    return float(np.nanmedian(x[m]))


def _renormalize_at_base(x: np.ndarray, y: np.ndarray, x0: float) -> np.ndarray:
    """Return y / y(x0) using linear interpolation at x0."""
    xs, ys = _sorted_xy(x, y)
    if xs.size < 2:
        return y
    # numpy.interp requires increasing x
    y0 = float(np.interp(x0, xs, ys))
    if (not np.isfinite(y0)) or (y0 == 0.0):
        return y
    return np.asarray(y, float) / y0


def prepare_scan_for_plot(kind: str, scan: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, str]:
    """Apply requested normalizations + short axis labels.

    Normalizations:
      - x-axis shown as fraction relative to inferred base (except temp, g_small)
      - y-axis re-centered so y(base)=1 for the same set (except temp, g_small)
    """
    x = np.asarray(scan["x"], float)
    y = np.asarray(scan["y"], float)

    # For g-scans: always display the axis in multiples of standard gravity [g]
    # so that wide scans do not show 0..30 (m/s^2) when the intent is 0..3 [g].
    if kind in ("g_small", "g_wide"):
        x, _ = _g_axis_from_file(str(scan.get("npz_path", "")), x)

    # Short labels + units (requested)
    xlabel_map = {
        "B_r": r"Mag. remanence [$B_r/B_{r0}$]",
        "chi": r"Mag. susc. [$\chi/\chi_0$]",
        "temp": r"Temp. change [$^\circ\mathrm{C}$]",
        "g_small": r"",
        "g_wide": r"Grav. const. [$g$]",
    }
    xlabel = xlabel_map.get(kind, "Parameter")

    # Exclusions requested by user (no x/y renormalisation), but keep unit formatting.
    if kind in ("temp", "g_small"):
        return x, y, xlabel

    # For the wide g scan: keep x in absolute multiples of g (units [g])
    # while still enforcing y(base)=1 at 1 g.
    if kind == "g_wide":
        y = _renormalize_at_base(x, y, 1.0)
        return x, y, xlabel

    x0 = BASE_X.get(kind, _infer_base_x(x))
    if np.isfinite(x0) and x0 != 0.0:
        x = x / x0
        y = _renormalize_at_base(x, y, 1.0)
    return x, y, xlabel

def plot_2d_kxkz_panel(ax: plt.Axes, x: np.ndarray, y: np.ndarray) -> None:
    ax.plot(x, y, "--")
    ax.set_xlabel(r"$k_z/k_{z0}$")
    ax.set_ylabel(r"$k_x/k_{x0}$")
    # Center x-label to match the 1D panels.
    ax.xaxis.label.set_horizontalalignment("center")
    
    # Add your custom x-ticks here
    ax.set_xticks([1,2, 3,4])
    
    tight_limits(ax, x, y, xpad_rel=(0.0, 0.02), ypad_rel=(0.02, 0.10), xtrim_hi_rel=0.0)
    # For 2D, do not trim x-upper; it can visually clip the loop/peak.



def make_1d_plot(outdir: Path, tag: str, scan: Dict[str, np.ndarray], xlabel: str, ylabel: str, width_mm: float) -> None:
    fig_w = float(width_mm) / 25.4
    fig_h = 0.75 * fig_w
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    plot_1d_panel(ax, scan["x"], scan["y"], xlabel=xlabel, ylabel=ylabel, xlabel_align=("left" if tag=="g_small" else "center"))
    fig.tight_layout(pad=0.1)
    save_all_formats(fig, outdir / f"{tag}_1d")
    plt.close(fig)


def make_2d_plot(outdir: Path, tag: str, curve: Dict[str, np.ndarray], width_mm: float) -> None:
    fig_w = float(width_mm) / 25.4
    fig_h = 0.75 * fig_w
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    plot_2d_kxkz_panel(ax, curve["x"], curve["y"])
    fig.tight_layout(pad=0.1)
    save_all_formats(fig, outdir / f"{tag}_kx_over_kx0_vs_kz_over_kz0")
    plt.close(fig)


def _chi_axis(x: np.ndarray) -> Tuple[np.ndarray, str]:
    x = np.asarray(x, float)
    # If stored as fraction (0.5..2), convert to percent.
    if np.nanmax(x) <= 10.0:
        return 100.0 * x, r"$\chi$ [%]"
    return x, r"$\chi$ [%]"


def _g_axis_from_file(path: str, x: np.ndarray) -> Tuple[np.ndarray, str]:
    """
    If g was stored in SI, we can still plot as multiples of its median value.
    If the scan already stored multiples, leave as is.
    """
    x = np.asarray(x, float)
    # If values look like ~ 9.81, convert to multiples of median.
    if np.nanmax(x) > 3.5:
        g0 = np.nanmedian(x[np.isfinite(x)])
        if g0 == 0 or not np.isfinite(g0):
            return x, "g"
        return x / g0, "g"
    return x, "g"


# -----------------------------
# Tiled figure
# -----------------------------
def make_tiled_figure(
    outdir: Path,
    scans: Dict[str, Dict[str, np.ndarray]],
    kxkz: Optional[Dict[str, np.ndarray]],
    width_mm: float,
    panel_labels: bool = True,
) -> None:
    """
    3 rows x 2 cols:
      TL: B_r
      TR: chi
      ML: temp
      MR: kxkz
      BL: g_small
      BR: g_wide
    """
    fig_w = float(width_mm) / 25.4
    # Slightly taller to fit 3 rows
    fig_h = 1.35 * fig_w
    fig, axs = plt.subplots(3, 2, figsize=(fig_w, fig_h))

    def annotate(ax, s):
        # Upper-left, capital letters (A., B., ...) as requested.
        ax.text(0.02, 0.98, s, transform=ax.transAxes, va="top", ha="left")

    labels = ["A.", "B.", "C.", "D.", "E.", "F."]

    # --- B_r ---
    if "B_r" in scans:
        s = scans["B_r"]
        x, y, xlab = prepare_scan_for_plot("B_r", s)
        # Add ~10% extra y-range compared with other panels to accommodate labels.
        plot_1d_panel(axs[0,0], x, y, xlabel=xlab, ylabel=s["ylabel"], ypad_rel=(0.02, 0.20))
        if panel_labels: annotate(axs[0,0], labels[0])
    else:
        axs[0,0].axis("off")

    # --- chi ---
    if "chi" in scans:
        s = scans["chi"]
        x, y, xlab = prepare_scan_for_plot("chi", s)
        plot_1d_panel(axs[0,1], x, y, xlabel=xlab, ylabel=s["ylabel"])
        if panel_labels: annotate(axs[0,1], labels[1])
    else:
        axs[0,1].axis("off")

    # --- temp ---
    if "temp" in scans:
        s = scans["temp"]
        x, y, xlab = prepare_scan_for_plot("temp", s)
        plot_1d_panel(axs[1,0], x, y, xlabel=xlab, ylabel=s["ylabel"])
        if panel_labels: annotate(axs[1,0], labels[2])
    else:
        axs[1,0].axis("off")

    # --- kxkz ---
    if kxkz is not None:
        plot_2d_kxkz_panel(axs[1,1], kxkz["x"], kxkz["y"])
        if panel_labels: annotate(axs[1,1], labels[3])
    else:
        axs[1,1].axis("off")

    # --- g_small ---
    if "g_small" in scans:
        s = scans["g_small"]
        x, y, xlab = prepare_scan_for_plot("g_small", s)
        plot_1d_panel(axs[2,0], x, y, xlabel=xlab, ylabel=s["ylabel"], xlabel_align="left")
        if panel_labels: annotate(axs[2,0], labels[4])
    else:
        axs[2,0].axis("off")

    # --- g_wide ---
    if "g_wide" in scans:
        s = scans["g_wide"]
        x, y, xlab = prepare_scan_for_plot("g_wide", s)
        plot_1d_panel(axs[2,1], x, y, xlabel=xlab, ylabel=s["ylabel"])
        if panel_labels: annotate(axs[2,1], labels[5])
    else:
        axs[2,1].axis("off")

    # Reduce whitespace between panels but avoid clipping labels
    fig.tight_layout(pad=0.2)
    save_all_formats(fig, outdir / "tiled_3x2")
    plt.close(fig)


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="Root folder containing scan_* outputs")
    ap.add_argument("--out", default="figures_small", help="Output folder")
    ap.add_argument("--width-mm", type=float, default=55.0, help="Single-panel width in mm")
    ap.add_argument("--tile-width-mm", type=float, default=120.0, help="Tiled figure width in mm")
    ap.add_argument("--font-size", type=float, default=11.0, help="Base font size")
    ap.add_argument("--no-tile", action="store_true", help="Do not generate tiled 3x2 figure")
    ap.add_argument("--no-individual", action="store_true", help="Do not generate individual plots")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    outdir = Path(args.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    set_compact_style(args.font_size)

    # Load required scans for paper tile
    scans_needed = ["B_r", "chi", "temp", "g_small", "g_wide"]
    scans: Dict[str, Dict[str, np.ndarray]] = {}

    for k in scans_needed:
        p = find_scan_1d(root, k)
        if p is None:
            continue
        try:
            s = load_1d_npz(p)
            scans[k] = s
        except Exception as e:
            print(f"[WARN] Failed to load {k} scan from {p}: {e}")

    # Load kx-kz curve (smoothed) if present
    kxkz = None
    p2d = find_kxkz_2d(root)
    if p2d is not None:
        try:
            kxkz = load_kxkz_2d(p2d)
        except Exception as e:
            print(f"[WARN] Failed to load kx-kz 2D curve from {p2d}: {e}")

    # Individual plots
    if not args.no_individual:
        # Make the five requested 1D plots if present
        for k in scans_needed:
            if k not in scans:
                continue
            s = scans[k]
            x, y, xlabel = prepare_scan_for_plot(k, s)
            ss = dict(s)
            ss["x"] = x
            ss["y"] = y
            make_1d_plot(outdir, k, ss, xlabel=xlabel, ylabel=ss["ylabel"], width_mm=args.width_mm)

        # And the kx-kz smooth plot if present
        if kxkz is not None:
            make_2d_plot(outdir, "kxkz_smooth", kxkz, width_mm=args.width_mm)

    # Tiled figure
    if not args.no_tile:
        make_tiled_figure(outdir, scans, kxkz, width_mm=args.tile_width_mm, panel_labels=True)

    print(f"Saved figures to: {outdir}")


if __name__ == "__main__":
    main()
