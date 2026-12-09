"""Spinor CAMM and picture-change-corrected CAMM (small molecules, fast settings)."""
import numpy as np
from pyscf import gto, dft, x2c
import camm_pyscf as cp

HBR = 'H 0 0 0; Br 0 0 1.414'


def _sfx2c(atom):
    mol = gto.M(atom=atom, basis='def2-svp', verbose=0)
    return dft.RKS(mol, xc='pbe0').x2c().run(conv_tol=1e-11)


def test_picture_change_dipole():
    """Molecular dipole from picture-change CAMM = PySCF's picture-change-corrected dipole."""
    mf = _sfx2c(HBR)
    M, idx = cp.camm_picture_change(mf, kmax=1, grid_level=5)
    mm = cp.molecular_moments(mf.mol, M, idx, kmax=1)
    mu = np.array([mm[(1, 0, 0)], mm[(0, 1, 0)], mm[(0, 0, 1)]])
    assert np.allclose(mu, mf.dip_moment(unit='AU', verbose=0, picture_change=True), atol=1e-5)


def test_picture_change_potential_small():
    mf = _sfx2c(HBR)
    P = np.array([[0.0, 0.0, 7.0]])
    v0 = cp.electrostatic_potential(mf.mol, mf.make_rdm1(), P)
    v1 = cp.potential_picture_change(mf, P)
    assert abs(v1[0] - v0[0]) < 1e-6


def test_spinor_camm_sums_to_dipole():
    mol = gto.M(atom=HBR, basis='def2-svp', verbose=0)
    mf = x2c.UKS(mol)
    mf.xc = 'pbe0'
    mf.run(conv_tol=1e-10)
    M, idx = cp.camm_spinor(mol, mf.make_rdm1(), kmax=1)
    assert abs(M[:, 0].sum()) < 1e-8
    mm = cp.molecular_moments(mol, M, idx, kmax=1)
    sf = _sfx2c(HBR)
    mu_sf = cp.dipole_from_dm(mol, sf.make_rdm1())
    assert abs(mm[(0, 0, 1)] - mu_sf[2]) < 5e-3            # spin-orbit changes the dipole of HBr only slightly
