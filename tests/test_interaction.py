"""Multipole energies converge to the exact electrostatic energy at long range."""
import numpy as np
from pyscf import gto, dft
import camm_pyscf as cp
from conftest import WATER


def _pair(shift):
    a = gto.M(atom=WATER, basis='def2-svp', verbose=0)
    b = gto.M(atom=WATER, basis='def2-svp', verbose=0).set_geom_(a.atom_coords() + [0, 0, shift], unit='bohr')
    dms = [dft.RKS(m, xc='pbe0').run(conv_tol=1e-11).make_rdm1() for m in (a, b)]
    return a, b, dms


def test_exact_vs_multipole_long_range():
    a, b, (da, db) = _pair(15.0)
    exact = cp.exact_elst(a, da, b, db)
    assert abs(exact['total'] - cp.exact_elst(b, db, a, da)['total']) < 1e-12      # symmetric
    MA, idx = cp.camm(a, da)
    MB, _ = cp.camm(b, db)
    E = cp.multipole_energy(a.atom_coords(), MA, idx, b.atom_coords(), MB, idx, lmax=4)
    assert abs(np.cumsum(E)[-1] - exact['total']) < 2e-7             # R = 15 bohr, complete to R^-5


def test_potential(water):
    mol, dm = water
    M, idx = cp.camm(mol, dm)
    P = np.array([[0.0, 0.0, 12.0], [9.0, 4.0, -3.0]])
    exact = cp.electrostatic_potential(mol, dm, P)
    multi = np.cumsum(cp.multipole_potential(mol.atom_coords(), M, idx, P), axis=0)[-1]
    assert np.allclose(exact, multi, atol=1e-6)
