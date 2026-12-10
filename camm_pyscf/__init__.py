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

Distributed multipole objects (DMTP): rigid transformations, interaction energies/couplings, file I/O
  camm_dmtp(mol, dm)                  CAMM/TrCAMM as a DMTP
  cabmm(mol, dm, bonds)               cumulative atomic and bond multipole moments
  lmtp(mf, method='boys')             localized molecular orbital multipoles
  esp_charges(mol, dm, nuclear)       ESP-fitted charges; TrESP with a transition density and nuclear=False
  interaction(A, B), rigid_scan(A, B, frames)   energies (couplings for transition sets) of two DMTP sets
  read_clmb / DMTP.write_clmb         'coulomb' format of Coulomb.py/LIBBBG (CAMM, ChelpG, SolCAMM, ...)
All quantities in atomic units.
"""
from .moments import (KMAX, all_indices, multi_indices, tensor_component, camm, molecular_moments,
                      dipole_from_dm, axial_components)
from .interaction import multipole_energy, multipole_potential, electrostatic_potential, exact_elst
from .excited import tddft_unrelaxed_ddm, tddft_relaxed_ddm, transition_dm
from .relativistic import camm_spinor, camm_picture_change, potential_picture_change
from .dmtp import (DMTP, interaction, rigid_scan, rotation_matrix, kabsch, rotate_moments, read_clmb,
                   HARTREE2KCAL, HARTREE2CM)
from .partition import camm_dmtp, cabmm, find_bonds, lmtp, localized_orbitals
from .esp import esp_charges, esp_points

__version__ = '0.2.1'

# names used by the scripts of the original project (camm_pyscf.py, December 2026)
_component = tensor_component
KMAX_INT = KMAX
