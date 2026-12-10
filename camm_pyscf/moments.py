"""Cumulative atomic multipole moments (CAMM) from a one-particle density matrix.

Definition (Sokalski & Poirier, Chem. Phys. Lett. 98, 86 (1983); Sokalski & Sawaryn, J. Chem. Phys. 87,
526 (1987)): the density matrix is partitioned in the Mulliken way.  Every product of basis functions
chi_r chi_s with chi_r centred on atom a is assigned to atom a and expanded about its nucleus R_a,

    M^a_{klm} = Z_a delta_{k+l+m,0} - sum_{r in a} sum_s P_sr < s | (x-X_a)^k (y-Y_a)^l (z-Z_a)^m | r >.

For a symmetric P each mixed product (r on a, s on b) is thus split half/half between the two atoms, and each
half is expanded about its own centre.  The moments are Cartesian, non-traceless and carry no 1/n! factors;
together they reproduce the molecular multipole moments exactly up to the highest rank kept.

With nuclear=False and a transition density matrix the same formula gives transition CAMM (TrCAMM).

Conventions used throughout the package
  * atomic units (bohr, hartree, e);
  * a moment component is labelled by its Cartesian exponents n = (kx, ky, kz), rank |n| = kx + ky + kz;
  * the moments of all atoms are stored in an array M of shape (natm, ncomp), with the columns ordered as in
    all_indices(kmax): rank 0, then the 3 rank-1 components, the 6 rank-2 components, ...
"""
import itertools
import math

import numpy as np

KMAX = 4                                    # highest rank with an analytic PySCF integral (int1e_rrrr)
_INTOR = {1: 'int1e_r', 2: 'int1e_rr', 3: 'int1e_rrr', 4: 'int1e_rrrr'}


# ----------------------------------------------------------------------------------------------- indices
def multi_indices(rank):
    """Cartesian exponents (kx, ky, kz) with kx + ky + kz = rank."""
    return [n for n in itertools.product(range(rank + 1), repeat=3) if sum(n) == rank]


def all_indices(kmax):
    """Cartesian exponents of all ranks 0..kmax, in the column order of the moment arrays."""
    return [n for k in range(kmax + 1) for n in multi_indices(k)]


def tensor_component(n):
    """Position of x^kx y^ky z^kz in the flattened 3^k Cartesian tensor returned by PySCF (int1e_r...r).

    PySCF returns e.g. int1e_rr as the 9 components xx, xy, xz, yx, ...; any of the equivalent permutations
    can be used, here the one with the x indices first.
    """
    k = sum(n)
    if k == 0:
        return 0
    axes = (0,) * n[0] + (1,) * n[1] + (2,) * n[2]
    return int(np.ravel_multi_index(axes, (3,) * k))


def factorial3(n):
    """n! for a Cartesian multi-index: kx! ky! kz!."""
    return math.factorial(n[0]) * math.factorial(n[1]) * math.factorial(n[2])


# ------------------------------------------------------------------------------------------------ CAMM
def moment_integrals(mol, origin, kmax=KMAX, shls_slice=None):
    """AO integrals <r|(x-X)^kx (y-Y)^ky (z-Z)^kz|s> about `origin`, as {rank: array (3^rank, nao_r, nao_s)}.

    shls_slice = (i0, i1, j0, j1) restricts the rows and columns to shells i0..i1-1 and j0..j1-1."""
    if kmax > KMAX:
        raise ValueError(f'kmax <= {KMAX} (highest rank of the analytic moment integrals in PySCF)')
    with mol.with_common_orig(origin):
        ints = {0: mol.intor('int1e_ovlp', shls_slice=shls_slice)[None]}
        for k in range(1, kmax + 1):
            ints[k] = mol.intor(_INTOR[k], shls_slice=shls_slice)
    return ints


def camm(mol, dm, kmax=KMAX, nuclear=True):
    """Cumulative atomic multipole moments of a molecule.

    Parameters
    ----------
    mol : pyscf.gto.Mole
    dm : (nao, nao) array
        Spin-summed AO density matrix (for UHF/UKS pass dm[0] + dm[1]).  For TrCAMM pass a transition
        density matrix and nuclear=False.  A non-symmetric matrix is symmetrised.
    kmax : int
        Highest rank of the moments (<= 4).  The multipole interaction energy of two molecules described by
        moments up to rank kmax is complete up to R^-(kmax + 1), i.e. up to R^-5 for kmax = 4
        (see interaction.multipole_energy).
    nuclear : bool
        Add the nuclear charges (for atoms described with an ECP: the effective charges).

    Returns
    -------
    M : (natm, ncomp) array of the moments of the total charge density (nuclei - electrons)
    idx : list of Cartesian exponents labelling the columns of M
    """
    dm = 0.5 * (dm + dm.T)
    idx = all_indices(kmax)
    aoslice = mol.aoslice_by_atom()
    coords = mol.atom_coords()
    M = np.zeros((mol.natm, len(idx)))
    for a in range(mol.natm):
        s0, s1, p0, p1 = aoslice[a]                     # shells and basis functions centred on atom a
        # only the rows r in a are needed, so the integrals are computed for these rows only; the total cost
        # is then that of one set of moment integrals over the whole basis
        ints = moment_integrals(mol, coords[a], kmax, shls_slice=(s0, s1, 0, mol.nbas))
        for c, n in enumerate(idx):
            op = ints[sum(n)][tensor_component(n)]
            # rows r in a, all columns s:  -sum_{r in a, s} P_rs <r|O|s>
            M[a, c] = -np.einsum('rs,rs->', dm[p0:p1], op)
    if nuclear:
        M[:, 0] += mol.atom_charges()
    return M, idx


def molecular_moments(coords, M, idx, origin=(0.0, 0.0, 0.0), kmax=2):
    """Molecular Cartesian moments about `origin` obtained by translating the atomic moments.

    Uses (r - O)^n = sum_m binom(n, m) (R_a - O)^(n-m) (r - R_a)^m, which is exact for every rank n that does not
    exceed the highest rank of the atomic moments.  Returns {n: value}.
    """
    if hasattr(coords, 'atom_coords'):                  # a Mole object may be passed instead of coordinates
        coords = coords.atom_coords()
    shift = np.asarray(coords) - np.asarray(origin)
    out = {}
    for n in all_indices(kmax):
        total = 0.0
        for c, m in enumerate(idx):
            if any(m[i] > n[i] for i in range(3)):
                continue
            d = np.array([n[i] - m[i] for i in range(3)])
            binom = np.prod([math.comb(n[i], m[i]) for i in range(3)])
            total += binom * np.sum(M[:, c] * np.prod(shift ** d, axis=1))
        out[n] = total
    return out


def dipole_from_dm(mol, dm, origin=(0.0, 0.0, 0.0), nuclear=True):
    """Dipole moment (a.u.) directly from the density matrix, for checks of the CAMM."""
    with mol.with_common_orig(origin):
        r = mol.intor('int1e_r')
    mu = -np.einsum('xrs,rs->x', r, dm)
    if nuclear:
        mu += np.einsum('a,ax->x', mol.atom_charges(), mol.atom_coords() - np.asarray(origin))
    return mu


def axial_components(M, idx, atom, u):
    """Charge, dipole component and quadrupole component Theta_uu = (3 u.Q.u - tr Q)/2 of one atom along the unit
    vector u (e.g. the C->X direction of a halogen bond donor).  Q is the non-traceless Cartesian second moment."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    m = M[atom]
    mu = np.array([m[idx.index(n)] for n in multi_indices(1)[::-1]])     # (1,0,0), (0,1,0), (0,0,1)
    Q = np.empty((3, 3))
    for i in range(3):
        for j in range(3):
            n = tuple(int(i == a) + int(j == a) for a in range(3))
            Q[i, j] = m[idx.index(n)]
    return m[0], float(mu @ u), float(0.5 * (3 * u @ Q @ u - np.trace(Q)))
