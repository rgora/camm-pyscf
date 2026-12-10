"""DMTP objects: rigid transformations, CABMM, LMTP, ESP/TrESP, interactions and the coulomb file format."""
import numpy as np
from pyscf import gto, dft, scf, tdscf
import camm_pyscf as cp
from conftest import WATER


def _mol_dm(coords=None):
    mol = gto.M(atom=WATER, basis='def2-svp', verbose=0)
    if coords is not None:
        mol.set_geom_(coords, unit='bohr')
    mf = dft.RKS(mol, xc='pbe0').run(conv_tol=1e-11)
    return mol, mf


def _moments_equal(A, B, origin=(0.3, -0.2, 0.5), atol=1e-8):
    a, b = A.molecular_moments(origin), B.with_rank(A.kmax).molecular_moments(origin)
    assert np.allclose(a.M, b.M, atol=atol)


def test_rotation_matches_rotated_density(water):
    mol, dm = water
    A = cp.camm_dmtp(mol, dm)
    rot = cp.rotation_matrix([1.0, 2.0, -0.5], 0.7)
    shift = np.array([1.0, -2.0, 0.5])
    mol2, mf2 = _mol_dm(mol.atom_coords() @ rot.T + shift)
    B = cp.camm_dmtp(mol2, mf2.make_rdm1())
    Ar = A.transformed(rot, shift)
    assert np.allclose(Ar.origins, B.origins, atol=1e-10)
    assert np.allclose(Ar.M, B.M, atol=1e-6)


def test_superimpose_and_scan(water):
    mol, dm = water
    A = cp.camm_dmtp(mol, dm)
    rot = cp.rotation_matrix([0.0, 1.0, 1.0], 1.1)
    target = A.transformed(rot, [5.0, 0.0, 0.0])
    placed = A.superimposed(target.structure)
    assert placed.info['rmsd'] < 1e-10
    assert np.allclose(placed.M, target.M, atol=1e-12)
    frames = [[0, 0, z] for z in (8.0, 10.0)] + [(rot, [0.0, 9.0, 0.0])]
    scan = cp.rigid_scan(A, A, frames, lmax=4)
    assert np.allclose(scan[0], cp.interaction(A, A.translated([0, 0, 8.0]), lmax=4))
    assert np.allclose(scan[2], cp.interaction(A, A.transformed(rot, [0, 9.0, 0]), lmax=4))
    # energy invariant under a common rigid motion
    other = A.transformed(rot, [0, 9.0, 0])
    R2 = cp.rotation_matrix([1, 0, 0], 0.4)
    assert np.isclose(cp.interaction(A, other).sum(), cp.interaction(A.transformed(R2), other.transformed(R2)).sum())


def test_recentered_is_molecular(water):
    mol, dm = water
    A = cp.camm_dmtp(mol, dm)
    mm = A.molecular_moments([0.0, 0.0, 0.0])
    ref = cp.molecular_moments(mol, A.M, A.idx, kmax=4)
    assert np.allclose([ref[n] for n in A.idx], mm.M[0])
    assert np.allclose(mm.M[0, 1:4][::-1], cp.dipole_from_dm(mol, dm))


def test_cabmm(water):
    mol, dm = water
    D = cp.cabmm(mol, dm)
    assert D.info['bonds'] == [(0, 1), (0, 2)] and D.nsites == 5
    _moments_equal(D, cp.camm_dmtp(mol, dm))                 # same molecular moments as CAMM, up to rank 4
    C = cp.cabmm(mol, dm, bonds=[])
    assert np.allclose(C.M, cp.camm_dmtp(mol, dm).M, atol=1e-12)


def test_lmtp():
    mol, mf = _mol_dm()
    D = cp.lmtp(mf)
    assert D.nsites == mol.natm + mol.nelectron // 2
    _moments_equal(D, cp.camm_dmtp(mol, mf.make_rdm1()), atol=1e-7)
    P = np.array([[0.0, 0.0, 14.0], [10.0, 5.0, -4.0]])
    exact = cp.electrostatic_potential(mol, mf.make_rdm1(), P)
    assert np.allclose(D.potential(P).sum(axis=0), exact, atol=1e-6)


def test_lmtp_unrestricted():
    mol = gto.M(atom='O 0 0 0; H 0 0 1.85', basis='def2-svp', spin=1, unit='bohr', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-11)
    D = cp.lmtp(mf, method='pm')
    dm = mf.make_rdm1()
    _moments_equal(D, cp.camm_dmtp(mol, dm[0] + dm[1]), atol=1e-7)


def test_esp(water):
    mol, dm = water
    D = cp.esp_charges(mol, dm)
    q = D.component((0, 0, 0))
    assert abs(q.sum()) < 1e-10 and q[0] < -0.5 and D.info['rrms'] < 0.15   # typical MK value for water: ~0.1
    Dd = cp.esp_charges(mol, dm, dipole=True)
    mu = (Dd.component((0, 0, 0)) @ mol.atom_coords())
    assert np.allclose(mu, cp.dipole_from_dm(mol, dm), atol=1e-8)


def test_tresp_and_trcamm_coupling():
    """pi->pi* of ethylene: TrCAMM and TrESP couplings of two stacked molecules vs the exact Coulomb coupling."""
    mol = gto.M(atom='C 0 0 0.667; C 0 0 -0.667; H 0 0.923 1.238; H 0 -0.923 1.238; H 0 0.923 -1.238; '
                     'H 0 -0.923 -1.238', basis='def2-svp', verbose=0)
    mf = dft.RKS(mol, xc='pbe0').run(conv_tol=1e-10)
    td = tdscf.TDA(mf)
    td.nstates = 3
    td.kernel()
    t = cp.transition_dm(td, int(np.argmax(td.oscillator_strength())))
    T = cp.esp_charges(mol, t, nuclear=False)
    assert abs(T.component((0, 0, 0)).sum()) < 1e-10
    A = cp.camm_dmtp(mol, t, nuclear=False)
    for d, tol_camm, tol_esp in ((7.0, 0.03, 0.3), (15.0, 0.01, 0.1)):
        shift = np.array([d, 0.0, 0.0])
        mol_b = mol.copy().set_geom_(mol.atom_coords() + shift, unit='bohr')
        exact = cp.exact_elst(mol, t, mol_b, t)['ee']                   # Coulomb coupling of the two transitions
        v_camm = cp.interaction(A, A.translated(shift), lmax=4).sum()
        v_esp = cp.interaction(T, T.translated(shift)).sum()
        assert abs(v_camm - exact) < tol_camm * abs(exact)
        assert abs(v_esp - exact) < tol_esp * abs(exact)


def test_clmb_roundtrip(tmp_path, water):
    mol, dm = water
    D = cp.cabmm(mol, dm)
    f = tmp_path / 'w.clmb'
    D.write_clmb(f)
    R = cp.read_clmb(f)
    assert np.allclose(R.M, D.M, atol=1e-6 * np.abs(D.M).max()) and np.allclose(R.origins, D.origins)
    D.write_clmb(f, traceless=True)
    T = cp.read_clmb(f)
    assert T.info['traceless_input']
    P = np.array([[0.0, 9.0, 3.0], [-7.0, 2.0, 8.0]])
    assert np.allclose(T.potential(P).sum(axis=0), D.potential(P).sum(axis=0), atol=1e-6)
    g = tmp_path / 'w.npz'
    D.save(g)
    L = cp.DMTP.load(g)
    assert np.array_equal(L.M, D.M) and L.kind == 'CABMM' and L.symbols == D.symbols
