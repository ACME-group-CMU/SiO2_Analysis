# Relaxed structures

`relaxed_structures/` holds every DFT-relaxed RSL structure analyzed in the paper:
2893 24-atom, 878 36-atom, and 372 48-atom cells (4143 in total).

- Files are named `<atoms>_<index>.vasp`, for example `24_0.vasp`.
- Each file is a VASP POSCAR with direct (fractional) coordinates. Any reader that
  understands POSCAR works, for example `pymatgen.core.Structure.from_file`.
- The first line gives the total energy of the relaxed cell in Rydberg, from
  Quantum ESPRESSO with the PBE functional and the settings in
  `examples/qe/SiO2_24_0.vc-relax.in`.

The full Quantum ESPRESSO outputs are too large to include and are available from
the corresponding author on request.
