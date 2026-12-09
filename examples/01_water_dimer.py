"""Convergence of the CAMM electrostatic energy of the water dimer with the order of R^-n,
compared with the exact electrostatic energy of the two monomer densities.

Run:  python 01_water_dimer.py
"""
import numpy as np
from pyscf import gto, dft
import camm_pyscf as cp

HK = 627.509474                                   # kcal/mol per hartree

water_a = 'O -1.551 -0.115 0.000; H -1.934 0.763 0.000; H -0.600 0.041 0.000'
water_b = 'O  1.351  0.111 0.000; H  1.680 -0.374 -0.759; H  1.680 -0.374 0.759'

for shift in (0.0, 1.0, 2.0):                     # move monomer B away along x (angstrom)
    mol_a = gto.M(atom=water_a, basis='def2-tzvp', verbose=0)
    mol_b = gto.M(atom=water_b, basis='def2-tzvp', verbose=0)
    mol_b.set_geom_(mol_b.atom_coords(unit='angstrom') + [shift, 0, 0])
    # monomer densities, each in its own basis set
    dm_a = dft.RKS(mol_a, xc='pbe0').run().make_rdm1()
    dm_b = dft.RKS(mol_b, xc='pbe0').run().make_rdm1()

    M_a, idx = cp.camm(mol_a, dm_a)               # moments up to rank 4 (hexadecapole)
    M_b, _ = cp.camm(mol_b, dm_b)
    # energy resolved by order: E[L] ~ R^-(L+1); complete up to L = 4 (R^-5)
    E = cp.multipole_energy(mol_a.atom_coords(), M_a, idx, mol_b.atom_coords(), M_b, idx, lmax=4)
    exact = cp.exact_elst(mol_a, dm_a, mol_b, dm_b)['total']

    print(f'shift {shift:.1f} A   CAMM R^-1..R^-5 (cumulative): '
          + ' '.join(f'{e:8.3f}' for e in np.cumsum(E) * HK) + f'   exact {exact * HK:8.3f} kcal/mol')
