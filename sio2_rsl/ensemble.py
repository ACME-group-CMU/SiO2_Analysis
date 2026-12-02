"""Per-structure observables, unweighted ensemble averages and bootstrap intervals.

Every relaxed structure counts once (the high-temperature limit of a Boltzmann
average), so the ensemble value is a plain mean over structures. S(q) is the one
exception: each q bin is weighted by its number of k-points.
"""
import re

import numpy as np
from scipy.stats import bootstrap

from . import bonds, rings, scattering


def read_energy(path):
    """Total energy (Ry) from a POSCAR comment line containing 'Energy = <value>'."""
    with open(path) as fh:
        return float(re.search(r'Energy\s*=\s*(-?[\d.]+)', fh.readline()).group(1))


def analyze(structure, cutoff=bonds.SI_O_CUTOFF):
    """Every per-structure observable used in the paper."""
    s_q, s_counts = scattering.structure_factor(structure)
    angles = bonds.bond_angles(structure, cutoff)
    si = bonds.symbols(structure) == 'Si'
    return {
        'rho': len(structure) / structure.volume,  # atoms/Å^3
        'S_q': s_q,
        'S_q_counts': s_counts,
        'g_r': scattering.pair_distributions(structure),
        'qn': bonds.qn_fractions(structure, cutoff),
        'si_coordination': np.bincount(bonds.coordination(structure, cutoff)[si], minlength=9),
        **{k: np.histogram(a, bonds.ANGLE_EDGES, density=True)[0] for k, a in angles.items()},
        'rings': rings.corner_rings(structure, cutoff),
    }


def binned_mean(values, counts, axis=0):
    """Mean of a binned quantity over structures, each bin weighted by its sample count."""
    counts = np.where(np.isfinite(values), counts, 0)
    with np.errstate(invalid='ignore'):
        return np.sum(np.nan_to_num(values) * counts, axis=axis) / np.sum(counts, axis=axis)


def bootstrap_ci(*arrays, statistic=None, n_resamples=2000, level=0.95, seed=0):
    """Percentile bootstrap interval (lo, hi) over structures (the leading axis).

    The default statistic is the mean of a single array; pass S and counts with
    statistic=binned_mean for S(q).
    """
    res = bootstrap(arrays, statistic or (lambda x, axis: np.mean(x, axis=axis)), paired=len(arrays) > 1,
                    n_resamples=n_resamples, confidence_level=level, method='percentile', random_state=seed)
    return res.confidence_interval
