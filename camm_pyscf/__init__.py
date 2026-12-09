"""camm_pyscf: cumulative atomic multipole moments (CAMM) and transition CAMM for PySCF densities.

Main functions
  camm(mol, dm)                       CAMM up to rank 4 (Mulliken partitioning of the density matrix)
  multipole_energy(...)               interaction energy of two sets of moments, resolved by R^-(L+1)
  multipole_potential(...)            potential of a set of moments at given points
  exact_elst(molA, dmA, molB, dmB)    exact electrostatic energy of two monomer densities
  electrostatic_potential(mol, dm, P) exact potential of a molecule at given points
  tddft_relaxed_ddm / tddft_unrelaxed_ddm / transition_dm   excited-state and transition densities
  camm_spinor                         CAMM of two-component (spin-orbit) densities
  camm_picture_change                 CAMM with picture-change-transformed operators (sfX2C)
All quantities in atomic units.
"""
from .moments import (KMAX, all_indices, multi_indices, tensor_component, camm, molecular_moments,
                      dipole_from_dm, axial_components)
from .interaction import multipole_energy, multipole_potential, electrostatic_potential, exact_elst
from .excited import tddft_unrelaxed_ddm, tddft_relaxed_ddm, transition_dm
from .relativistic import camm_spinor, camm_picture_change, potential_picture_change

__version__ = '0.1.0'

# names used by the scripts of the original project (camm_pyscf.py, December 2026)
_component = tensor_component
KMAX_INT = KMAX
