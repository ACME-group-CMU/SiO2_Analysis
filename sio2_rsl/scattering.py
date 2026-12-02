"""Neutron structure factor and pair distribution functions.

S(q) is evaluated on the reciprocal lattice of the periodic cell,

    S(k) = 1 + (|F(k)|^2 / N - <b^2>) / <b>^2,    F(k) = sum_j b_j exp(i k.r_j),

the Faber-Ziman total structure factor (Phil. Mag. 11, 153 (1965)) with neutron
scattering lengths b, then averaged in |k| bins. Only k commensurate with the cell
contribute, so no real-space cutoff or window function is needed.

g(r) extends past half the cell width (cells here are ~7 Å), which rules out
minimum-image RDF routines such as ASE's get_rdf; distances come from the full
periodic neighbour list instead.
"""
from itertools import product

import numpy as np

from .bonds import neighbors, symbols

NEUTRON_B = {'Si': 4.1491, 'O': 5.803}  # fm
Q_EDGES = np.linspace(0.4, 12.0, 117)   # 1/Å
R_EDGES = np.linspace(0.0, 8.0, 321)    # Å
PAIRS = (('Si', 'O'), ('Si', 'Si'), ('O', 'O'))


def structure_factor(structure, q_edges=Q_EDGES, b=NEUTRON_B):
    """Binned S(q) and the number of k-points per bin (S is NaN where there are none).

    Keep the counts: an ensemble average weights each bin by them (ensemble.binned_mean).
    """
    b = np.array([b[s] for s in symbols(structure)])
    recip = structure.lattice.reciprocal_lattice.matrix
    n = [int(np.ceil(q_edges[-1] / np.linalg.norm(v))) + 1 for v in recip]
    hkl = np.array([h for h in product(*(range(-m, m + 1) for m in n)) if any(h)])
    k = hkl @ recip
    q = np.linalg.norm(k, axis=1)
    k, q = k[q <= q_edges[-1]], q[q <= q_edges[-1]]

    amp = np.exp(1j * k @ structure.cart_coords.T) @ b
    s_k = 1 + (np.abs(amp) ** 2 / len(b) - np.mean(b ** 2)) / b.mean() ** 2

    idx = np.digitize(q, q_edges) - 1
    ok = (idx >= 0) & (idx < len(q_edges) - 1)
    counts = np.bincount(idx[ok], minlength=len(q_edges) - 1)
    total = np.bincount(idx[ok], weights=s_k[ok], minlength=len(q_edges) - 1)
    with np.errstate(invalid='ignore'):
        return total / counts, counts


def pair_distributions(structure, r_edges=R_EDGES):
    """Total g(r) and the partials in PAIRS, as {'total': g, ('Si', 'O'): g, ...}."""
    sym = symbols(structure)
    i, j, _, _, dist = neighbors(structure, r_edges[-1])
    r = 0.5 * (r_edges[:-1] + r_edges[1:])
    shell = 4 * np.pi * r ** 2 * np.diff(r_edges) / structure.volume

    def g(mask, n_a, n_b):
        return np.histogram(dist[mask], r_edges)[0] / (n_a * n_b * shell)

    out = {'total': g(slice(None), len(sym), len(sym))}
    for a, c in PAIRS:
        out[(a, c)] = g((sym[i] == a) & (sym[j] == c), np.sum(sym == a), np.sum(sym == c))
    return out


def reduced_pdf(r, g, rho):
    """D(r) = 4 pi r rho (g(r) - 1), rho in atoms/Å^3."""
    return 4 * np.pi * r * rho * (g - 1.0)
