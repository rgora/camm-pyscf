"""CAMM reproduce the molecular multipole moments exactly (up to the highest rank kept)."""
import numpy as np
import camm_pyscf as cp


def test_total_charge_and_dipole(water):
    mol, dm = water
    M, idx = cp.camm(mol, dm)
    assert abs(M[:, 0].sum()) < 1e-8                                   # neutral molecule
    mm = cp.molecular_moments(mol, M, idx, kmax=1)
    mu = np.array([mm[(1, 0, 0)], mm[(0, 1, 0)], mm[(0, 0, 1)]])
    assert np.allclose(mu, cp.dipole_from_dm(mol, dm), atol=1e-10)


def test_second_moments_about_arbitrary_origin(water):
    mol, dm = water
    M, idx = cp.camm(mol, dm)
    origin = np.array([0.3, -0.7, 1.1])
    mm = cp.molecular_moments(mol, M, idx, origin=origin, kmax=2)
    with mol.with_common_orig(origin):
        rr = mol.intor('int1e_rr').reshape(3, 3, mol.nao, mol.nao)
    r, z = mol.atom_coords() - origin, mol.atom_charges()
    for i in range(3):
        for j in range(3):
            n = tuple(int(i == a) + int(j == a) for a in range(3))
            ref = -np.einsum('rs,rs->', rr[i, j], dm) + np.sum(z * r[:, i] * r[:, j])
            assert abs(mm[n] - ref) < 1e-9


def test_index_conventions():
    idx = cp.all_indices(4)
    assert len(idx) == 1 + 3 + 6 + 10 + 15
    assert cp.tensor_component((0, 0, 0)) == 0
    assert cp.tensor_component((1, 1, 0)) == 1        # xy in the 3x3 tensor
    assert cp.tensor_component((0, 0, 2)) == 8        # zz
