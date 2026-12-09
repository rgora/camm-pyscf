"""CAMM for relativistic densities: two-component (spinor) densities and picture-change-corrected moments.

Spin-free X2C (PySCF `mf.x2c()`, sfX2C-1e) gives a real AO density matrix, so camm() applies to it directly.
Two notes on its use (see the README):
  * Non-relativistic and sfX2C densities should be compared in the same basis set.  The contraction coefficients
    of the x2c-*all basis sets are optimised for the relativistic Hamiltonian and describe the core poorly in a
    non-relativistic calculation; uncontract the basis set of the heavy atoms (gto.uncontract) for such
    comparisons.
  * Strictly, property operators should undergo the same X2C transformation as the Hamiltonian (picture change;
    Kello & Sadlej, Int. J. Quantum Chem. 68, 159 (1998)).  camm_picture_change() does this for the moment
    operators.  For the valence properties of interest here (atomic moments, potentials outside the molecule)
    the effect was found to be below 1e-5 a.u., so the untransformed camm() is normally sufficient.

Two-component X2C with spin-orbit coupling (pyscf.x2c.UKS / UHF / GHF) uses a spinor basis; camm_spinor()
partitions the spinor density matrix in the same Mulliken way.
"""
import numpy as np
from pyscf import dft, lib

from .moments import KMAX, all_indices, tensor_component

_SPINOR_INTOR = {0: 'int1e_ovlp_spinor', 1: 'int1e_r_spinor', 2: 'int1e_rr_spinor',
                 3: 'int1e_rrr_spinor', 4: 'int1e_rrrr_spinor'}
_INTOR = {1: 'int1e_r', 2: 'int1e_rr', 3: 'int1e_rrr', 4: 'int1e_rrrr'}


# ----------------------------------------------------------------------------------- two-component densities
def camm_spinor(mol, dm, kmax=KMAX, nuclear=True):
    """CAMM from a two-component (spinor) density matrix, e.g. of pyscf.x2c.UKS.

    The spinor basis functions of atom a are rows aoslice_2c_by_atom()[a, 2:4].  The Hermitian part
    (D O + O D)/2 is partitioned, so that the moments are real and sum to the molecular moments.
    Returns M (natm, ncomp), idx, as camm().
    """
    idx = all_indices(kmax)
    aoslice = mol.aoslice_2c_by_atom()
    coords = mol.atom_coords()
    M = np.zeros((mol.natm, len(idx)))
    for a in range(mol.natm):
        p0, p1 = aoslice[a, 2], aoslice[a, 3]
        with mol.with_common_orig(coords[a]):
            ints = {k: mol.intor(_SPINOR_INTOR[k]) for k in range(kmax + 1)}
        ints[0] = ints[0][None]
        for c, n in enumerate(idx):
            op = ints[sum(n)][tensor_component(n)]
            herm = 0.5 * (dm @ op + op @ dm)
            M[a, c] = -np.trace(herm[p0:p1, p0:p1]).real
    if nuclear:
        M[:, 0] += mol.atom_charges()
    return M, idx


# ----------------------------------------------------------------------------------------- picture change
class _GradientQuadrature:
    """Numerical matrices  sum_k <d_k chi_i| f |d_k chi_j>  on a DFT grid of the (uncontracted) X2C basis.

    These are the small-component blocks of a multiplicative operator f(r) in the spin-free X2C picture-change
    transformation (up to the factor 1/(4c^2)).  Grids of level 6 without pruning reproduce the analytic p.r.p
    integrals (dipole operator) in Tr(D w) to about 1e-6 a.u. for At and Pt.
    """

    def __init__(self, xmol, level=6, block=6000):
        self.xmol = xmol
        grids = dft.gen_grid.Grids(xmol)
        grids.level, grids.prune = level, None
        grids.build()
        self.coords, self.weights, self.block = grids.coords, grids.weights, block

    def matrices(self, functions):
        nao = self.xmol.nao
        acc = [np.zeros((nao, nao)) for _ in functions]
        for i in range(0, len(self.weights), self.block):
            c, w = self.coords[i:i + self.block], self.weights[i:i + self.block]
            grad = self.xmol.eval_gto('GTOval_ip', c)                 # (3, ngrid, nao)
            for f, a in zip(functions, acc):
                fw = f(c) * w
                for k in range(3):
                    a += (grad[k] * fw[:, None]).T @ grad[k]
        return acc


def camm_picture_change(mf, dm=None, atoms=None, kmax=KMAX, grid_level=6):
    """CAMM with picture-change-transformed moment operators for a spin-free X2C mean-field object.

    For each atom a and each moment operator O = (r - R_a)^n the large-component block v = <chi|O|chi> (analytic)
    and the small-component block w = (1/4c^2) sum_k <d_k chi|O|d_k chi> (grid quadrature) are combined by
    mf.with_x2c.picture_change((v, w)), i.e. in the same way as in PySCF's picture-change-corrected dipole moment.
    The resulting matrices are in the basis of `mf.mol` and are partitioned as in camm().

    Parameters
    ----------
    mf : SCF object of the sfX2C type (e.g. dft.RKS(mol).x2c())
    dm : density matrix (default mf.make_rdm1())
    atoms : atoms for which the moments are computed (default all); rows of the other atoms are zero
    Returns M (natm, ncomp), idx.
    """
    mol, x2c = mf.mol, mf.with_x2c
    dm = mf.make_rdm1() if dm is None else dm
    if dm.ndim == 3:
        dm = dm[0] + dm[1]
    xmol = x2c.get_xmol()[0]
    c2 = (0.5 / lib.param.LIGHT_SPEED) ** 2
    quad = _GradientQuadrature(xmol, level=grid_level)
    idx = all_indices(kmax)
    atoms = range(mol.natm) if atoms is None else atoms
    aoslice = mol.aoslice_by_atom()
    coords = mol.atom_coords()
    M = np.zeros((mol.natm, len(idx)))
    for a in atoms:
        R = coords[a]
        with xmol.with_common_orig(R):
            v_ints = {0: xmol.intor_symmetric('int1e_ovlp')[None]}
            for k in range(1, kmax + 1):
                v_ints[k] = xmol.intor(_INTOR[k])
        polynomials = [(lambda n: (lambda r: np.prod((r - R) ** np.array(n), axis=1)))(n) for n in idx]
        w_mats = quad.matrices(polynomials)
        p0, p1 = aoslice[a, 2], aoslice[a, 3]
        for c, n in enumerate(idx):
            v = v_ints[sum(n)][tensor_component(n)]
            op = x2c.picture_change((v, w_mats[c] * c2))
            M[a, c] = -np.einsum('rs,rs->', dm[p0:p1], op[p0:p1])
        M[a, 0] += mol.atom_charges()[a]
    return M, idx


def potential_picture_change(mf, points, dm=None):
    """Exact electrostatic potential of an sfX2C density at `points` with the picture-change-transformed
    operator 1/|r - P| (analytic v = int1e_rinv and w = int1e_prinvp / (4c^2))."""
    mol, x2c = mf.mol, mf.with_x2c
    dm = mf.make_rdm1() if dm is None else dm
    xmol = x2c.get_xmol()[0]
    c2 = (0.5 / lib.param.LIGHT_SPEED) ** 2
    r, z = mol.atom_coords(), mol.atom_charges()
    out = []
    for P in np.atleast_2d(points):
        # explicit matrices: picture_change() builds its own copy of xmol, without the rinv origin set here
        with xmol.with_rinv_origin(P):
            v, w = xmol.intor('int1e_rinv'), xmol.intor('int1e_prinvp') * c2
        op = x2c.picture_change((v, w))
        out.append(np.sum(z / np.linalg.norm(r - P, axis=1)) - np.einsum('ij,ji->', op, dm))
    return np.array(out)
