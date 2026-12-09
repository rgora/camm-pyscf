import pytest
from pyscf import gto, dft, lib

lib.num_threads(2)

WATER = 'O 0.000 0.000 0.117; H 0.000 0.757 -0.467; H 0.000 -0.757 -0.467'


@pytest.fixture(scope='session')
def water():
    """Water, PBE0/def2-SVP: molecule and density matrix."""
    mol = gto.M(atom=WATER, basis='def2-svp', verbose=0)
    mf = dft.RKS(mol, xc='pbe0').run(conv_tol=1e-11)
    return mol, mf.make_rdm1()
