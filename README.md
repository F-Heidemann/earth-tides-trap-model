# Earth tides trap model

Numerical model of the diamagnetic trap behind Fig. 3 of T. M. Fuchs, E. Simcox,
M. Hawker, F. J. Headley and H. Ulbricht, "Detection of the Earth Tides by
Diamagnetic Levitation", [arXiv:2606.14738](https://arxiv.org/abs/2606.14738).

The code solves the levitation potential of a graphite sheet above a 2×2
checkerboard magnet array (paper Eqs. 4–7, supplement Eqs. S4–S8). It finds the
equilibrium height and the spring constants k_q = ∂²U/∂q² at equilibrium, and
scans how they change with remanence B_r, susceptibility χ, temperature, g and
mass.

## Files

| File | Role |
|---|---|
| `scan_zmode.py` | z-mode engine for Fig. 3 panels A, B, C, E, F. Anisotropic χ (χ_ab = −82 ppm, χ_c = −582 ppm). |
| `scan_xmode.py` | x-mode engine for the k_x/k_z panel D. The saved panel-D data use the anisotropic χ of `scan_zmode.py`; the default in this file is isotropic χ = −207 ppm, which gives a laterally unstable trap at φ = π/4. |
| `scan_zmode_isotropic_chi.py` | z-mode variant with isotropic χ = −207 ppm and mass 1.19 g. |
| `plot.py` | Builds the Fig. 3 panels from `scan_*/*.npz`. |
| `check_trap.py` | Fast independent evaluation of the same model (fixed Gauss–Legendre quadrature): equilibria, k_z, k_x and their sensitivity to B_r, χ and g, in about 15 s. |
| `reference_outputs/` | Saved scan data (`.npz`, `.csv`) for the Fig. 3 panels. |

## Running

Python 3.10+ with the packages in `requirements.txt`.

```bash
pip install -r requirements.txt
python3 check_trap.py                                  # ~15 s
python3 plot.py --root reference_outputs --out figures # Fig. 3 panels from the saved data
python3 scan_zmode.py                                  # full z-mode scans, writes scan_*/ (slow)
python3 scan_xmode.py                                  # x-mode scans (slow)
```

## Parameters

The saved scans use a sheet mass of 0.901 g (graphite, ρL²δ). `check_trap.py`
also evaluates 1.19 g (graphite plus mirror, Table I), at which
k_z/k_x ≈ 51. Temperature enters through B_r(T)/B_r0 = 1 − 0.0012 T and
χ(T)/χ0 = 1 − 0.0015 T, with T in °C relative to the baseline.
