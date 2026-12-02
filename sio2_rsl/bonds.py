"""Si-O bond network: coordination, Q^n and bond angles.

Rings, angles, Q^n and coordination all come from one bond table, so they share
the same cutoff and periodic-image bookkeeping.
"""
from itertools import combinations

import numpy as np

SI_O_CUTOFF = 2.0  # Å
MAX_QN = 8
ANGLE_EDGES = np.linspace(0.0, 180.0, 181)  # deg


def symbols(structure):
    return np.array([sp.symbol for sp in structure.species])


def neighbors(structure, r):
    """Periodic pairs closer than r: (i, j, image of j, vector i->j, distance).

    Coordinates are wrapped into the cell and pairs sorted by (i, j, image), so
    image labels and the order in which equal-length rings are found are reproducible.
    """
    structure = structure.copy()
    structure.translate_sites(range(len(structure)), 0, to_unit_cell=True)
    i, j, img, dist = structure.get_neighbor_list(r)
    order = np.lexsort((img[:, 2], img[:, 1], img[:, 0], j, i))
    i, j, img, dist = i[order], j[order], img[order].astype(int), dist[order]
    vec = structure.cart_coords[j] + img @ structure.lattice.matrix - structure.cart_coords[i]
    return i, j, img, vec, dist


def bond_table(structure, cutoff=SI_O_CUTOFF):
    """Per atom, a list of (neighbour, image, vector) for each Si-O bond.

    Neighbours keep their periodic image, so bonds to two images of one atom stay
    distinct; rings that close through an image depend on this.
    """
    sym = symbols(structure)
    table = [[] for _ in structure]
    for a, b, im, v, _ in zip(*neighbors(structure, cutoff)):
        if sym[a] != sym[b]:
            table[a].append((int(b), tuple(im), v))
    return table


def coordination(structure, cutoff=SI_O_CUTOFF):
    """Number of Si-O bonds per atom."""
    return np.array([len(arms) for arms in bond_table(structure, cutoff)])


def qn_fractions(structure, cutoff=SI_O_CUTOFF):
    """Fraction of Si with n bridging O (bonded to exactly two Si), for n = 0..MAX_QN."""
    table = bond_table(structure, cutoff)
    si = np.flatnonzero(symbols(structure) == 'Si')
    n_bridging = [sum(len(table[o]) == 2 for o, _, _ in table[s]) for s in si]
    return np.bincount(n_bridging, minlength=MAX_QN + 1)[:MAX_QN + 1] / len(si)


def bond_angles(structure, cutoff=SI_O_CUTOFF):
    """Si-O-Si and O-Si-O angles (deg) between bond vectors to the bonded images."""
    out = {'si_o_si': [], 'o_si_o': []}
    for sym, arms in zip(symbols(structure), bond_table(structure, cutoff)):
        key = 'si_o_si' if sym == 'O' else 'o_si_o'
        for (_, _, u), (_, _, v) in combinations(arms, 2):
            cos = u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
            out[key].append(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    return {k: np.array(v) for k, v in out.items()}
