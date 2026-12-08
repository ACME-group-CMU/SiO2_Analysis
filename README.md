# SiO2_Analysis

Code for the analysis of random-superlattice (RSL) ensembles of amorphous SiO2
relaxed with DFT, as used in the paper below. It contains the RSL structure
generator, an example Quantum ESPRESSO input, and the structural analysis:
Si-O bonding and Q^n speciation, ring statistics (one shortest ring per O-Si-O
corner, self-image rings flagged), bond-angle distributions, partial and total
g(r), D(r), the neutron Faber-Ziman S(q) evaluated on the reciprocal lattice of
each cell, unweighted ensemble averages with bootstrap confidence intervals, and
the fictive-temperature extrapolation of Raman ring concentrations. All 4143
relaxed structures analyzed in the paper, with their DFT energies, are in
`data/relaxed_structures/` (see `data/README.md`).

If you use this code, please cite:

> R. Stone and R. Kurchin, *Random Structure Sampling for Vitreous Silica: Domain
> of Validity for Network Topology* (in preparation).

## Install

```
pip install -e .
```

Requires Python 3.9+, NumPy 2, SciPy and pymatgen.

## Modules

| Module | Contents |
|---|---|
| `sio2_rsl.generate` | RSL structure generator (Stevanović 2016). |
| `sio2_rsl.bonds` | Periodic Si-O bond table (2.0 Å), coordination, Q^n, bond angles. |
| `sio2_rsl.rings` | Corner rings (King's criterion as applied by Rino et al.), R_n and self-image fractions. |
| `sio2_rsl.scattering` | Neutron S(q) on the reciprocal lattice, total and partial g(r), D(r). |
| `sio2_rsl.ensemble` | Per-structure observables, k-point-weighted mean for S(q), bootstrap CIs. |
| `sio2_rsl.fictive` | Arrhenius extrapolation of Raman 3MR/4MR concentrations in fictive temperature. |

## Usage

```python
import numpy as np
from pathlib import Path
from pymatgen.core import Structure
from sio2_rsl import ensemble, rings

obs = [ensemble.analyze(Structure.from_file(p)) for p in Path('data/relaxed_structures').glob('24_*.vasp')]
R = np.array([rings.rings_per_si(o['rings']) for o in obs])  # R_n per structure
lo, hi = ensemble.bootstrap_ci(R)                            # 2000 resamples, 95%
print('3MR per Si:', R[:, 3].mean(), (lo[3], hi[3]))
```

Ensemble averages are unweighted (each relaxed structure counts once): a plain
mean over structures, except S(q), where each q bin is weighted by its number of
k-points. `examples/analyze_ensemble.py` runs the full set of observables on a
directory of structures.

## Quantum ESPRESSO example

`examples/qe/SiO2_24_0.vc-relax.in` is the pw.x input for one 24-atom cell, as
run. Every relaxation used the same settings; only the cell, positions and
k-point grid change between structures. Each structure was relaxed three times
in succession, each run starting from the previous result. The pseudopotentials
are from PSlibrary 1.0.0 (https://github.com/dalcorso/pslibrary); set
`pseudo_dir` to where they are.
