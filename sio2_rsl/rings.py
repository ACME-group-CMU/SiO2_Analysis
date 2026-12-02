"""Ring statistics: one shortest ring per O-Si-O corner.

King's shortest-path criterion as applied by Rino et al., Phys. Rev. B 47, 3053
(1993). For each Si and each pair of its bonded O, find the shortest closed Si-O
loop that leaves through one O and returns through the other. Ring size n is the
number of Si. r_n (Rino's Table I quantity, summing to ~6 in a perfect network) is
the number of corners per Si whose ring has n Si, and R_n = r_n / n is reported as
rings per Si. This assumes each ring is the shortest ring at each of its n corners.

In cells this small a loop can pass through two periodic images of the same atom.
Such self-image rings are real rings of the periodic microstate, so they are
counted in r_n and also tallied separately.
"""
from collections import deque
from itertools import combinations, permutations

import numpy as np

from .bonds import SI_O_CUTOFF, bond_table, symbols

MAX_RING = 14


def _far_si(table, f, o, o_img):
    """Si bonded to O (at image o_img relative to f), other than f itself, as (Si, image)."""
    out = set()
    for s, s_img, _ in table[o]:
        im = tuple(p + q for p, q in zip(o_img, s_img))
        if not (s == f and im == (0, 0, 0)):
            out.add((s, im))
    return out


def corner_rings(structure, cutoff=SI_O_CUTOFF, max_size=MAX_RING):
    """Shortest ring at every O-Si-O corner of one structure.

    Returns {'r': corner count by ring size (array indexed by n), 'self_image': the
    same for rings through two images of one atom, 'corners', 'no_ring', 'n_si'}.
    A corner with a non-bridging O, or with no ring up to max_size, has no ring.
    """
    table = bond_table(structure, cutoff)
    sym = symbols(structure)

    # Si-Si adjacency through a shared O, with the relative image of the far Si
    adj = {}
    for o in np.flatnonzero(sym == 'O'):
        for (sa, ia, _), (sb, ib, _) in permutations(table[o], 2):
            rel = tuple(q - p for p, q in zip(ia, ib))
            if not (sa == sb and rel == (0, 0, 0)):
                adj.setdefault(sa, set()).add((sb, rel))

    r = np.zeros(max_size + 1, int)
    r_self = np.zeros(max_size + 1, int)
    corners = no_ring = 0
    si = [int(s) for s in np.flatnonzero(sym == 'Si')]
    for f in si:
        for (o1, i1, _), (o2, i2, _) in combinations(table[f], 2):
            corners += 1
            starts, goals = _far_si(table, f, o1, i1), _far_si(table, f, o2, i2)
            if not starts or not goals:
                no_ring += 1
                continue
            common = starts & goals
            if common:  # both O bonded to the same second Si: edge-sharing 2MR
                s, _ = next(iter(common))
                r[2] += 1
                r_self[2] += int(s == f)
                continue

            # BFS over (Si, image) nodes; f itself (at the origin image) is excluded
            prev = {node: None for node in starts}
            queue = deque((node, 2) for node in starts)
            found = None
            while queue and found is None:
                (s, im), size = queue.popleft()
                if size >= max_size:
                    continue
                for c, rel in adj.get(s, ()):
                    node = (c, tuple(p + d for p, d in zip(im, rel)))
                    if node == (f, (0, 0, 0)) or node in prev:
                        continue
                    prev[node] = (s, im)
                    if node in goals:
                        found = (node, size + 1)
                        break
                    queue.append((node, size + 1))
            if found is None:
                no_ring += 1
                continue

            node, size = found
            atoms = [f]
            while node is not None:
                atoms.append(node[0])
                node = prev[node]
            r[size] += 1
            r_self[size] += int(len(set(atoms)) != len(atoms))

    return {'r': r, 'self_image': r_self, 'corners': corners, 'no_ring': no_ring, 'n_si': len(si)}


def rings_per_si(result):
    """R_n = r_n / n for one structure, indexed by n (entries 0 and 1 are zero)."""
    n = np.arange(len(result['r']))
    return result['r'] / result['n_si'] / np.maximum(n, 1)


def self_image_fraction(results):
    """Ensemble fraction of n-membered rings that are self-image rings, indexed by n."""
    r = np.mean([d['r'] / d['n_si'] for d in results], axis=0)
    rs = np.mean([d['self_image'] / d['n_si'] for d in results], axis=0)
    return np.divide(rs, r, out=np.zeros_like(r), where=r > 0)
