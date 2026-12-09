"""Relaxed excited-state density = finite-field derivative of the excited-state energy; transition density."""
import numpy as np
import pytest
from pyscf import gto, dft, tdscf
import camm_pyscf as cp

MOL = gto.M(atom='C 0 0 0; O 0 0 1.205; H 0 0.94 -0.59; H 0 -0.94 -0.59', basis='def2-svp', verbose=0)
with MOL.with_common_orig((0, 0, 0)):
    RZ = MOL.intor('int1e_r')[2]


def _run(field, tda):
    mf = dft.RKS(MOL, xc='camb3lyp')
    h = mf.get_hcore()
    mf.get_hcore = lambda *args: h + field * RZ
    mf.run(conv_tol=1e-12)
    td = (tdscf.TDA if tda else tdscf.TDDFT)(mf)
    td.nstates, td.conv_tol = 3, 1e-10
    td.kernel()
    return td


@pytest.mark.parametrize('tda', [True, False])
def test_relaxed_density_finite_field(tda):
    td = _run(0.0, tda)
    p0 = td._scf.make_rdm1()
    h = 1e-4
    tp, tm = _run(h, tda), _run(-h, tda)
    numeric = ((tp._scf.e_tot + tp.e[0]) - (tm._scf.e_tot + tm.e[0])) / (2 * h)
    analytic = np.einsum('rs,rs->', p0 + cp.tddft_relaxed_ddm(td, 0), RZ)
    assert abs(numeric - analytic) < 2e-6
    dp = cp.tddft_unrelaxed_ddm(td, 0)
    assert abs(np.einsum('rs,rs->', dp, MOL.intor('int1e_ovlp'))) < 1e-10     # trace of a difference density


def test_transition_dipole():
    td = _run(0.0, False)
    t = cp.transition_dm(td, 0)
    assert np.allclose(np.abs(cp.dipole_from_dm(MOL, t, nuclear=False)), np.abs(td.transition_dipole()[0]),
                       atol=1e-8)
