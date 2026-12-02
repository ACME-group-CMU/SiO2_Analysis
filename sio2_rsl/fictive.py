"""Upper bound on small-ring content of silica at a given fictive temperature.

Raman ring concentrations are extrapolated in T_f with an Arrhenius law anchored
at a reference concentration c_ref measured at T_ref:

    c_n(T_f) = c_ref exp[(dH_n / k_B) (1/T_ref - 1/T_f)]

Inputs (rings per Si after converting Umari et al.'s fraction of O in n-rings):
    c_ref   Umari, Gonze & Pasquarello, PRL 90, 027401 (2003), central and upper bound
    dH_n    Geissberger & Galeener, PRB 28, 3266 (1983): D2 (3MR) 0.40 +/- 0.03 eV,
            D1 (4MR) 0.14 +/- 0.02 eV
    T_ref   not reported for the Raman spectrum; 1200-1500 K brackets T_g of silica
"""
from itertools import product

import numpy as np

KB_EV = 8.617333e-5
F_O = {3: (0.0022, 0.0026), 4: (0.0036, 0.010)}       # fraction of O in n-rings: value, upper bound
DH = {3: (0.37, 0.43, 0.40), 4: (0.12, 0.16, 0.14)}   # eV: low, high, central
T_REF = (1200.0, 1500.0)                              # K
T_F_MEASURED = (1173.0, 1823.0)                       # K, range of Geissberger & Galeener


def raman_to_rings_per_si(f_o, n):
    """Convert a fraction of O in n-membered rings to rings per Si: n O per ring, N_O = 2 N_Si."""
    return 2 * f_o / n


def arrhenius(c_ref, dh, t_ref, t):
    return c_ref * np.exp(dh / KB_EV * (1 / t_ref - 1 / t))


def envelope(n, t):
    """(min, max) of c_n(T_f) over all combinations of c_ref, dH_n and T_ref."""
    curves = np.array([arrhenius(raman_to_rings_per_si(f, n), dh, tr, t)
                       for f, dh, tr in product(F_O[n], DH[n], T_REF)])
    return curves.min(axis=0), curves.max(axis=0)
