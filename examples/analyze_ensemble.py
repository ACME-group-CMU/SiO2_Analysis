"""Ensemble averages and 95% bootstrap intervals for a directory of relaxed SiO2 cells.

    python analyze_ensemble.py relaxed/ "*.vasp"
"""
import sys
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

from sio2_rsl import bonds, ensemble, rings, scattering

folder, pattern = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else '*.vasp')
obs = [ensemble.analyze(Structure.from_file(p)) for p in sorted(Path(folder).glob(pattern))]
print(f'{len(obs)} structures')

R = np.array([rings.rings_per_si(o['rings']) for o in obs])
lo, hi = ensemble.bootstrap_ci(R)
for n in range(2, 9):
    print(f'R_{n} = {R[:, n].mean():.4f} [{lo[n]:.4f}, {hi[n]:.4f}] rings per Si')

qn = np.array([o['qn'] for o in obs])
qn = np.column_stack([qn[:, :5], qn[:, 5:].sum(axis=1)])  # Q0..Q4, Q5+
lo, hi = ensemble.bootstrap_ci(qn)
for n, label in enumerate(['Q0', 'Q1', 'Q2', 'Q3', 'Q4', 'Q5+']):
    print(f'{label}: {100 * qn[:, n].mean():.1f}% [{100 * lo[n]:.1f}, {100 * hi[n]:.1f}]')

centers = 0.5 * (bonds.ANGLE_EDGES[:-1] + bonds.ANGLE_EDGES[1:])
for key in ('si_o_si', 'o_si_o'):
    p = np.mean([o[key] for o in obs], axis=0)
    print(f'{key}: peak {centers[np.argmax(p)]:.1f} deg, mean {np.average(centers, weights=p):.1f} deg')

q = 0.5 * (scattering.Q_EDGES[:-1] + scattering.Q_EDGES[1:])
S, counts = np.array([o['S_q'] for o in obs]), np.array([o['S_q_counts'] for o in obs])
S_lo, S_hi = ensemble.bootstrap_ci(S, counts, statistic=ensemble.binned_mean)
np.savetxt('sq.dat', np.column_stack([q, ensemble.binned_mean(S, counts), S_lo, S_hi]),
           header='q(1/A) S(q) ci_lo ci_hi')

r = 0.5 * (scattering.R_EDGES[:-1] + scattering.R_EDGES[1:])
g = np.mean([o['g_r']['total'] for o in obs], axis=0)
D = scattering.reduced_pdf(r, g, np.mean([o['rho'] for o in obs]))
np.savetxt('gr.dat', np.column_stack([r, g, D]), header='r(A) g(r) D(r)')
