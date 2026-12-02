"""Random superlattice (RSL) structure generator.

Algorithm and original code by V. Stevanović, Phys. Rev. Lett. 116, 075503 (2016),
as used for glasses by Jones & Stevanović, npj Comput. Mater. 6, 105 (2020).
Ported from the pylada implementation; the sequence of random draws is unchanged,
so a given seed gives the same structure.
"""
import random
from itertools import product

import numpy as np
from pymatgen.core import Lattice, Structure


def _random_cell(angles, cubic, rng):
    """Lattice vectors as rows, lengths 0.6-1.4 (arbitrary units), angles in `angles` (deg)."""
    while True:
        if cubic:
            a = b = c = 1.
            alpha = beta = gamma = np.pi / 2.
        else:
            a, b, c = (0.8 * rng.random() + 0.6 for _ in range(3))
            alpha, beta, gamma = (((angles[1] - angles[0]) * rng.random() + angles[0]) * np.pi / 180.
                                  for _ in range(3))
        c1 = c * np.cos(beta)
        c2 = c / np.sin(gamma) * (-np.cos(beta) * np.cos(gamma) + np.cos(alpha))
        if c**2 - (c1**2 + c2**2) > 0.:
            break
    return np.array([a * np.array([1., 0., 0.]),
                     b * np.array([np.cos(gamma), np.sin(gamma), 0.]),
                     np.array([c1, c2, np.sqrt(c**2 - (c1**2 + c2**2))])])


def _gaussian(x, width, center, cell):
    """Unnormalised Gaussian at x, summed over the 27 nearest images of center."""
    centers = [center + np.dot(cell, np.array([i, j, k]))
               for i in np.arange(-1, 2) for j in np.arange(-1, 2) for k in np.arange(-1, 2)]
    return sum(np.exp(-np.dot(x - c, x - c) / width**2) for c in centers)


def _place(grid, occupied, probability, rng, first=False):
    """Pick a free grid point with probability above a threshold that is relaxed until one exists."""
    if first:
        return rng.randint(0, len(grid) - 1)
    p_crit = 0.9
    free = [k for k in range(len(grid)) if probability[k] > p_crit and k not in occupied]
    while not free:
        p_crit -= 0.05
        free = [k for k in range(len(grid)) if probability[k] > p_crit and k not in occupied]
    return rng.choice(free)


def _min_distance(cell, positions):
    """Shortest interatomic distance, checking one shell of periodic images."""
    shifts = [np.dot(cell, np.array(n)) for n in product((-1, 0, 1), repeat=3)]
    d = (np.sqrt(np.dot(p - (q + t), p - (q + t))) for p in positions for q in positions for t in shifts)
    return min(x for x in d if x > 1e-6)


def rsl(species, counts, anions, angles=(60., 140.), min_distance=1.7, atomic_scale=2.,
        cubic=False, sublattice_range=(4, 7), rng=random):
    """One random-superlattice structure as a pymatgen Structure.

    Anions and cations are spread over the maxima and minima of cos(g.r), where g
    is a random reciprocal-lattice vector of a random cell, so cation-anion
    neighbours are favoured. The cell is then scaled up in steps of 0.2 until no
    two atoms are closer than `min_distance` (Å).

    species, counts, anions: e.g. ['Si', 'O'], [8, 16], [0, 1] (1 marks an anion).
    rng: anything with random(), randint() and choice(); defaults to the `random`
    module, so `random.seed(...)` makes a run reproducible.
    """
    cell = _random_cell(angles, cubic, rng).T  # lattice vectors as columns from here on
    rec = 2 * np.pi * np.linalg.inv(cell.T).T

    slat = [rng.randint(*sublattice_range) for _ in range(3)]
    g = slat[0] * rec[0] + slat[1] * rec[1] + slat[2] * rec[2]
    grid_an, grid_cat = [], []
    for x in np.arange(0., 1., 1. / (2 * slat[0])):
        for y in np.arange(0., 1., 1. / (2 * slat[1])):
            for z in np.arange(0., 1., 1. / (2 * slat[2])):
                p = np.dot(cell, np.array([x, y, z]))
                if np.cos(np.dot(g, p)) == 1.:
                    grid_an.append(p)
                elif np.cos(np.dot(g, p)) == -1.:
                    grid_cat.append(p)

    # Gaussian width: atomic_scale times the shortest spacing on each grid
    cat_radius = atomic_scale * min(np.sqrt(np.dot(grid_cat[0] - q, grid_cat[0] - q)) for q in grid_cat[1:])
    an_radius = atomic_scale * min(np.sqrt(np.dot(grid_an[0] - q, grid_an[0] - q)) for q in grid_an[1:])
    prob_an = np.ones(len(grid_an))
    prob_cat = np.ones(len(grid_cat))
    occ_an, occ_cat = [], []
    symbols, positions = [], []

    for sym, n, is_anion in zip(species, counts, anions):
        if not is_anion:
            continue
        for _ in range(n):
            k = _place(grid_an, occ_an, prob_an, rng, first=not occ_an)
            occ_an.append(k)
            symbols.append(sym)
            positions.append(grid_an[k])
            prob_an = prob_an - np.array([_gaussian(x, an_radius, grid_an[k], cell) for x in grid_an])
            prob_cat = prob_cat - np.array([_gaussian(x, an_radius, grid_an[k], cell) for x in grid_cat])

    for sym, n, is_anion in zip(species, counts, anions):
        if is_anion:
            continue
        for _ in range(n):
            k = _place(grid_cat, occ_cat, prob_cat, rng)
            occ_cat.append(k)
            symbols.append(sym)
            positions.append(grid_cat[k])
            prob_cat = prob_cat - np.array([_gaussian(x, cat_radius, grid_cat[k], cell) for x in grid_cat])

    scale, d_min = 1., _min_distance(cell, positions)
    while scale * d_min < min_distance:
        scale += 0.2
    return Structure(Lattice(cell.T * scale), symbols, np.array(positions) * scale,
                     coords_are_cartesian=True)
