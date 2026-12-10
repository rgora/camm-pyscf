"""Other distributed multipole models from a density matrix: CAMM as a DMTP object, CABMM and LMTP.

All moments are computed in one step about the point to which they belong (as camm() does for atoms): the
moment integrals are evaluated with the origin at that point and contracted with the part of the density
matrix assigned to it.

CABMM (cumulative atomic and bond multipole moments; multicentre cumulative moments: Sokalski, Sawaryn,
      J. Mol. Struct. THEOCHEM 256, 91 (1992); the partitioning follows the CABMM of Coulomb.py, B. Blasiak)
    The products chi_r chi_s with chi_r on atom a and chi_s on atom b are assigned
      * to atom a if b = a or if a and b are not bonded (half of the product, as in CAMM),
      * to the bond a-b, expanded about its midpoint, if a and b are bonded (both halves).
    With no bonds CABMM reduce to CAMM.

LMTP (localized molecular orbital multipoles)
    The occupied orbitals are localized (Boys, Pipek-Mezey or Edmiston-Ruedenberg) and the density of each
    localized orbital is expanded about its centroid <phi|r|phi>; the nuclear charges are separate sites.
"""
import numpy as np
from pyscf import lo
from pyscf.data import radii

from .moments import KMAX, all_indices, tensor_component, moment_integrals, camm
from .dmtp import DMTP


def _structure(mol):
    return dict(structure=mol.atom_coords(), symbols=[mol.atom_symbol(a) for a in range(mol.natm)])


def camm_dmtp(mol, dm, kmax=KMAX, nuclear=True, name=''):
    """CAMM (or TrCAMM with nuclear=False and a transition density) as a DMTP object."""
    M, idx = camm(mol, dm, kmax=kmax, nuclear=nuclear)
    return DMTP(mol.atom_coords(), M, idx, name=name, kind='CAMM' if nuclear else 'TrCAMM', **_structure(mol))


def _contract(dm, ints, idx, mask):
    """-sum_rs P_rs W_rs <r|O_n|s> for each component n (W: 0/1 weight matrix)."""
    dw = dm * mask
    return np.array([-np.einsum('rs,rs->', dw, ints[sum(n)][tensor_component(n)]) for n in idx])


def find_bonds(mol, scale=1.25):
    """Pairs of atoms closer than scale x the sum of their covalent radii."""
    r = mol.atom_coords()
    rad = radii.COVALENT[mol.atom_charges()]
    d = np.linalg.norm(r[:, None] - r[None], axis=2)
    return [(a, b) for a in range(mol.natm) for b in range(a + 1, mol.natm) if d[a, b] < scale * (rad[a] + rad[b])]


def cabmm(mol, dm, bonds=None, kmax=KMAX, nuclear=True, name=''):
    """Cumulative atomic and bond multipole moments.

    Parameters
    ----------
    mol, dm : molecule and AO density matrix (spin-summed; a transition density with nuclear=False)
    bonds : list of atom pairs (0-based); default find_bonds(mol)
    kmax, nuclear : as in camm()

    Returns a DMTP with the atoms first (in the order of mol) and then the bond midpoints (in the order of bonds).
    """
    dm = 0.5 * (dm + dm.T)
    bonds = find_bonds(mol) if bonds is None else [tuple(sorted(b)) for b in bonds]
    idx = all_indices(kmax)
    owner = np.zeros(mol.nao, dtype=int)
    for a, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        owner[p0:p1] = a
    bonded = np.zeros((mol.natm, mol.natm), dtype=bool)
    for a, b in bonds:
        bonded[a, b] = bonded[b, a] = True
    pair_bonded = bonded[owner[:, None], owner[None, :]]             # (nao, nao): row and column atoms bonded
    coords = mol.atom_coords()
    sl = mol.aoslice_by_atom()
    M, origins = [], []
    for a in range(mol.natm):                           # rows r in a, columns s on a or on non-bonded atoms
        s0, s1, p0, p1 = sl[a]
        mask = ~pair_bonded[p0:p1]
        ints = moment_integrals(mol, coords[a], kmax, shls_slice=(s0, s1, 0, mol.nbas))
        M.append(_contract(dm[p0:p1], ints, idx, mask))
        origins.append(coords[a])
    for a, b in bonds:                                  # rows in a, columns in b, and vice versa (symmetric P)
        mid = 0.5 * (coords[a] + coords[b])
        ints = moment_integrals(mol, mid, kmax, shls_slice=(sl[a, 0], sl[a, 1], sl[b, 0], sl[b, 1]))
        M.append(2.0 * _contract(dm[sl[a, 2]:sl[a, 3], sl[b, 2]:sl[b, 3]], ints, idx, 1.0))
        origins.append(mid)
    M = np.array(M)
    if nuclear:
        M[:mol.natm, 0] += mol.atom_charges()
    D = DMTP(origins, M, idx, name=name, kind='CABMM' if nuclear else 'TrCABMM', **_structure(mol))
    D.info['bonds'] = bonds
    return D


_LOCALIZERS = {'boys': lo.Boys, 'pm': lo.PM, 'er': lo.ER}


def localized_orbitals(mf, method='boys'):
    """Localized occupied orbitals of an RHF/RKS or UHF/UKS object: list of (orbitals, occupation)."""
    mol = mf.mol
    loc = _LOCALIZERS[method.lower()]
    C, occ = np.asarray(mf.mo_coeff), np.asarray(mf.mo_occ)
    if C.ndim == 2:                                                   # restricted
        if np.any((occ > 0) & (occ < 2)):
            raise ValueError('open-shell restricted wavefunction: use an unrestricted one')
        return [(loc(mol, C[:, occ > 0]).kernel(), 2.0)]
    return [(loc(mol, C[s][:, occ[s] > 0]).kernel(), 1.0) for s in range(2)]


def lmtp(mf, method='boys', kmax=KMAX, orbitals=None, name=''):
    """Localized molecular orbital multipoles.

    Parameters
    ----------
    mf : converged SCF object (RHF/RKS or UHF/UKS)
    method : 'boys', 'pm' (Pipek-Mezey) or 'er' (Edmiston-Ruedenberg)
    orbitals : optional list of (C, occupation) with already localized orbitals (columns of C)

    Returns a DMTP with the nuclear charges at the atoms (first natm sites) and the moments of the localized
    orbital densities about their centroids; info['centroids_of'] gives the orbital behind each site.
    """
    mol = mf.mol
    sets = localized_orbitals(mf, method) if orbitals is None else orbitals
    idx = all_indices(kmax)
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        r = mol.intor('int1e_r')
    origins = list(mol.atom_coords())
    M = [np.eye(len(idx))[0] * z for z in mol.atom_charges()]
    labels = [('nucleus', a) for a in range(mol.natm)]
    for s, (C, occ) in enumerate(sets):
        for i in range(C.shape[1]):
            c = C[:, i]
            dm = occ * np.outer(c, c)
            centroid = np.einsum('xrs,rs->x', r, np.outer(c, c))
            M.append(_contract(dm, moment_integrals(mol, centroid, kmax), idx, 1.0))
            origins.append(centroid)
            labels.append(('orbital', s, i))
    D = DMTP(origins, M, idx, name=name, kind='LMTP', **_structure(mol))
    D.info['sites'] = labels
    D.info['localization'] = method if orbitals is None else 'user'
    return D
