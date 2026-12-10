"""Distributed multipoles as objects: rigid transformations, interaction energies, potentials and file I/O.

A DMTP object holds a set of Cartesian moments M[site, component] expanded about the points `origins` (CAMM,
CABMM, LMTP, ESP charges, their transition counterparts, or any other distributed property such as
solvatochromic parameters), together with the molecular structure they belong to.  Rigid transformations of the
structure carry the origins and the moments with it, so that a set computed once can be placed at any position
and orientation (rigid scans, solute-solvent configurations), and two sets can be made to interact:

    A = cp.camm_dmtp(mol_a, dm_a)               # or cabmm(), lmtp(), esp_charges(), read_clmb(), load()
    B = cp.camm_dmtp(mol_b, dm_b)
    E = cp.interaction(A, B, lmax=4)            # E[L] ~ R^-(L+1), hartree
    for R in np.linspace(6, 12, 13):
        print(R, cp.interaction(A, B.translated([0, 0, R])).sum())

For two transition sets (TrCAMM, TrESP: nuclear=False) the interaction is the Coulomb coupling of the two
transitions.

Conventions as in moments.py: atomic units, non-traceless Cartesian moments without 1/n! factors, components
labelled by their exponents (kx, ky, kz) and ordered as all_indices(kmax).
"""
import itertools
import math

import numpy as np

from .moments import all_indices, multi_indices, tensor_component
from .interaction import multipole_energy, multipole_potential

BOHR = 0.52917721092                        # angstrom
HARTREE2KCAL = 627.5094740631
HARTREE2CM = 219474.6313632


class DMTP:
    """A set of distributed Cartesian multipole moments.

    Parameters
    ----------
    origins : (nsite, 3) array, expansion points (bohr)
    M : (nsite, ncomp) array of moments; columns labelled by idx
    idx : list of Cartesian exponents; default all_indices(kmax) deduced from ncomp
    structure : (natm, 3) array, coordinates of the atoms the set belongs to (bohr); default: the origins
    symbols : list of atomic symbols of the structure
    name, kind : free text (e.g. 'water PBE0/def2-TZVP', 'CAMM', 'TrESP', 'SolCAMM')
    """

    def __init__(self, origins, M, idx=None, structure=None, symbols=None, name='', kind=''):
        self.origins = np.array(origins, dtype=float).reshape(-1, 3)
        self.M = np.array(M, dtype=float).reshape(len(self.origins), -1)
        if idx is None:
            kmax = next(k for k in range(10) if len(all_indices(k)) == self.M.shape[1])
            idx = all_indices(kmax)
        self.idx = [tuple(int(i) for i in n) for n in idx]
        if len(self.idx) != self.M.shape[1]:
            raise ValueError('number of columns of M does not match idx')
        self.structure = self.origins.copy() if structure is None else np.array(structure, float).reshape(-1, 3)
        self.symbols = list(symbols) if symbols is not None else ['X'] * len(self.structure)
        self.name, self.kind = name, kind
        self.info = {}

    # ------------------------------------------------------------------------------------- basic properties
    @property
    def nsites(self):
        return len(self.origins)

    @property
    def kmax(self):
        return max(sum(n) for n in self.idx)

    def copy(self):
        new = DMTP(self.origins, self.M, self.idx, self.structure, self.symbols, self.name, self.kind)
        new.info = dict(self.info)
        return new

    def __repr__(self):
        return (f'DMTP({self.kind or "moments"}: {self.nsites} sites, rank <= {self.kmax}, '
                f'{len(self.structure)} atoms{", " + self.name if self.name else ""})')

    def component(self, n):
        """Column of the moments with exponents n, e.g. (0, 0, 0) for the charges; zeros if not present."""
        n = tuple(n)
        return self.M[:, self.idx.index(n)].copy() if n in self.idx else np.zeros(self.nsites)

    def with_rank(self, kmax):
        """Copy with the moments truncated or zero-padded to ranks 0..kmax."""
        idx = all_indices(kmax)
        M = np.column_stack([self.component(n) for n in idx])
        new = DMTP(self.origins, M, idx, self.structure, self.symbols, self.name, self.kind)
        new.info = dict(self.info)
        return new

    def __add__(self, other):
        """Union of two sets (e.g. several solvent molecules forming one environment)."""
        k = max(self.kmax, other.kmax)
        a, b = self.with_rank(k), other.with_rank(k)
        return DMTP(np.vstack([a.origins, b.origins]), np.vstack([a.M, b.M]), a.idx,
                    np.vstack([a.structure, b.structure]), a.symbols + b.symbols,
                    ' + '.join(s for s in (self.name, other.name) if s), self.kind if self.kind == other.kind else '')

    # ---------------------------------------------------------------------------------- moments of the set
    def recentered(self, new_origins):
        """Same distribution with every site expanded about a new point:

            M'_n = sum_{m <= n} binom(n, m) (O - O')^(n-m) M_m.

        Exact for ranks up to kmax (higher moments generated by the shift are not kept)."""
        new_origins = np.array(new_origins, float).reshape(-1, 3)
        if len(new_origins) == 1 and self.nsites > 1:
            new_origins = np.repeat(new_origins, self.nsites, axis=0)
        shift = self.origins - new_origins
        M = np.zeros_like(self.M)
        for c, n in enumerate(self.idx):
            for c2, m in enumerate(self.idx):
                if any(m[i] > n[i] for i in range(3)):
                    continue
                b = math.prod(math.comb(n[i], m[i]) for i in range(3))
                M[:, c] += b * np.prod(shift ** (np.array(n) - np.array(m)), axis=1) * self.M[:, c2]
        new = self.copy()
        new.origins, new.M = new_origins, M
        return new

    def molecular_moments(self, origin=(0.0, 0.0, 0.0)):
        """Total moments of the set about one point, as a one-site DMTP (exact up to kmax)."""
        one = self.recentered(np.repeat(np.reshape(origin, (1, 3)), self.nsites, axis=0))
        return DMTP(np.reshape(origin, (1, 3)), one.M.sum(axis=0)[None], self.idx, self.structure, self.symbols,
                    self.name, 'MMM')

    # ------------------------------------------------------------------------------- rigid transformations
    def transformed(self, rot=np.eye(3), shift=(0.0, 0.0, 0.0)):
        """Copy moved rigidly: r -> rot @ r + shift (structure, origins and moments; rot orthogonal)."""
        rot = np.asarray(rot, float)
        if not np.allclose(rot @ rot.T, np.eye(3), atol=1e-8):
            raise ValueError('rot must be an orthogonal matrix')
        new = self.copy()
        new.structure = self.structure @ rot.T + shift
        new.origins = self.origins @ rot.T + shift
        new.M = rotate_moments(self.M, self.idx, rot)
        return new

    def translated(self, shift):
        return self.transformed(np.eye(3), shift)

    def rotated(self, rot, centre=None):
        """Copy rotated by `rot` about `centre` (default: centroid of the structure)."""
        centre = self.structure.mean(axis=0) if centre is None else np.asarray(centre, float)
        return self.transformed(rot, centre - rot @ centre)

    def superimposed(self, target, atoms=None):
        """Copy placed onto the coordinates `target` (bohr) of the same atoms by the best rigid fit (Kabsch).

        atoms: indices of the atoms of the structure that correspond to the rows of target (default: all).
        The RMSD of the fit is stored in info['rmsd']."""
        atoms = np.arange(len(self.structure)) if atoms is None else np.asarray(atoms)
        rot, shift, rmsd = kabsch(self.structure[atoms], np.asarray(target, float))
        new = self.transformed(rot, shift)
        new.info['rmsd'] = rmsd
        return new

    # ------------------------------------------------------------------------------------------ properties
    def potential(self, points, lmax=None):
        """Potential of the set at `points`, resolved by rank: array (lmax + 1, npoints)."""
        return multipole_potential(self.origins, self.M, self.idx, points, lmax=lmax)

    def interaction(self, other, lmax=None, exclude=None):
        """Interaction energy with another set, resolved by total rank L: E[L] ~ R^-(L+1) (hartree)."""
        return multipole_energy(self.origins, self.M, self.idx, other.origins, other.M, other.idx,
                                lmax=lmax, exclude=exclude)

    # ----------------------------------------------------------------------------------------------- I/O
    def save(self, filename):
        """Save to a NumPy .npz file (lossless)."""
        np.savez(filename, origins=self.origins, M=self.M, idx=np.array(self.idx), structure=self.structure,
                 symbols=np.array(self.symbols), name=self.name, kind=self.kind)

    @classmethod
    def load(cls, filename):
        d = np.load(filename, allow_pickle=False)
        return cls(d['origins'], d['M'], [tuple(n) for n in d['idx']], d['structure'], list(d['symbols']),
                   str(d['name']), str(d['kind']))

    def write_clmb(self, filename, traceless=False):
        """Write in the 'coulomb' format of Coulomb.py/LIBBBG (moments up to rank 4, atomic units)."""
        with open(filename, 'w') as f:
            f.write(to_clmb(self, traceless))

    @classmethod
    def read_clmb(cls, filename, name=None, kind=''):
        return read_clmb(filename, name, kind)


# --------------------------------------------------------------------------------------- module functions
def interaction(A, B, lmax=None, exclude=None):
    """Interaction energy of two DMTP sets, resolved by total rank (see DMTP.interaction)."""
    return A.interaction(B, lmax=lmax, exclude=exclude)


def rigid_scan(A, B, frames, lmax=None):
    """Interaction of A with B moved rigidly by each frame.

    frames: iterable of shift vectors (bohr) or of (rot, shift) pairs applied to B.
    Returns an array (nframes, lmax + 1); .sum(axis=1) gives the total energies."""
    out = []
    for fr in frames:
        if isinstance(fr, tuple) and len(fr) == 2 and np.shape(fr[0]) == (3, 3):
            Bf = B.transformed(*fr)
        else:
            Bf = B.translated(fr)
        out.append(A.interaction(Bf, lmax=lmax))
    return np.array(out)


def rotation_matrix(axis, angle):
    """Rotation by `angle` (radians) about `axis` (right-hand rule)."""
    u = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def kabsch(P, Q):
    """Rotation and shift minimising |rot @ P_i + shift - Q_i|; returns (rot, shift, rmsd)."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    pc, qc = P.mean(axis=0), Q.mean(axis=0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    rot = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    shift = qc - rot @ pc
    rmsd = float(np.sqrt(np.mean(np.sum((P @ rot.T + shift - Q) ** 2, axis=1))))
    return rot, shift, rmsd


def rotate_moments(M, idx, rot):
    """Rotate Cartesian moments: each rank-k set of components is a symmetric tensor T_{i1..ik}, and
    T'_{i1..ik} = rot_{i1 j1} ... rot_{ik jk} T_{j1..jk}."""
    M = np.asarray(M, float)
    out = np.zeros_like(M)
    for k in sorted({sum(n) for n in idx}):
        comps = [n for n in idx if sum(n) == k]
        if k == 0:
            c = idx.index((0, 0, 0))
            out[:, c] = M[:, c]
            continue
        if len(comps) != len(multi_indices(k)):
            raise ValueError(f'incomplete set of rank-{k} components')
        T = np.zeros((len(M),) + (3,) * k)
        for axes in itertools.product(range(3), repeat=k):
            n = tuple(axes.count(i) for i in range(3))
            T[(slice(None),) + axes] = M[:, idx.index(n)]
        letters = 'abcdefgh'[:k]
        spec = ','.join(f'{u}{v}' for u, v in zip('ijkl'[:k], letters))
        Tr = np.einsum(f'{spec},z{letters}->z{"ijkl"[:k]}', *([rot] * k), T)
        flat = Tr.reshape(len(M), -1)
        for n in comps:
            out[:, idx.index(n)] = flat[:, tensor_component(n)]
    return out


# ----------------------------------------------------------------------- 'coulomb' format (Coulomb.py, LIBBBG)
# component order of the coulomb format; traceless form = Buckingham, which differs from the primitive form
# only by the trace parts and the factors 3/2, 5/2, 35/8 (the trace parts do not contribute to the potential)
_CLMB = {
    1: ['X', 'Y', 'Z'],
    2: ['XX', 'YY', 'ZZ', 'XY', 'XZ', 'YZ'],
    3: ['XXX', 'YYY', 'ZZZ', 'XXY', 'XXZ', 'XYY', 'YYZ', 'XZZ', 'YZZ', 'XYZ'],
    4: ['XXXX', 'YYYY', 'ZZZZ', 'XXXY', 'XXXZ', 'YYYX', 'YYYZ', 'ZZZX', 'ZZZY', 'XXYY', 'XXZZ', 'YYZZ',
        'XXYZ', 'YYXZ', 'ZZXY'],
}
_ROWS = {1: [3], 2: [6], 3: [6, 4], 4: [3, 6, 6]}
_TITLES = ['zeroth', 'first', 'second', 'third', 'fourth']
_BUCKINGHAM = {2: 3 / 2, 3: 5 / 2, 4: 35 / 8}


def _label_to_n(label):
    return tuple(label.count(c) for c in 'XYZ')


def _traceless(M, idx, k):
    """Buckingham traceless rank-k moments (k = 2, 3, 4) in the primitive component layout."""
    T = np.zeros((len(M),) + (3,) * k)
    for axes in itertools.product(range(3), repeat=k):
        T[(slice(None),) + axes] = M[:, idx.index(tuple(axes.count(i) for i in range(3)))]
    d = np.eye(3)
    if k == 2:
        tr = np.einsum('zii->z', T)
        out = 1.5 * T - 0.5 * tr[:, None, None] * d
    elif k == 3:
        t = np.einsum('zikk->zi', T)
        out = 2.5 * T - 0.5 * (np.einsum('zi,jk->zijk', t, d) + np.einsum('zj,ik->zijk', t, d)
                               + np.einsum('zk,ij->zijk', t, d))
    else:
        t = np.einsum('zijkk->zij', T)
        tt = np.einsum('zii->z', t)
        sym = sum(np.einsum(f'z{a},{b}->zijkl', t, d) for a, b in
                  (('kl', 'ij'), ('jl', 'ik'), ('jk', 'il'), ('il', 'jk'), ('ik', 'jl'), ('ij', 'kl')))
        dd = (np.einsum('ij,kl->ijkl', d, d) + np.einsum('ik,jl->ijkl', d, d) + np.einsum('il,jk->ijkl', d, d))
        out = 35 / 8 * T - 5 / 8 * sym + 1 / 8 * tt[:, None, None, None, None] * dd
    flat = out.reshape(len(M), -1)
    return {n: flat[:, tensor_component(n)] for n in multi_indices(k)}


def to_clmb(D, traceless=False):
    """Text of a DMTP in the coulomb format (structure and origins in bohr)."""
    D = D.with_rank(min(max(D.kmax, 3), 4))
    lines = [' SLV output file. All units in AU', '', f' --- {D.name or D.kind or "camm-pyscf"} ---', '']
    for k in range(D.kmax + 1):
        lines += [f' Distributed {_TITLES[k]}-order property', ' ---------------------------------', '']
        if k == 0:
            lines += [f'{q:16.6E}' for q in D.component((0, 0, 0))]
            lines.append('')
            continue
        values = (_traceless(D.M, D.idx, k) if traceless and k >= 2
                  else {n: D.component(n) for n in multi_indices(k)})
        labels, pos = _CLMB[k], 0
        for w in _ROWS[k]:
            lines.append(' '.join(f'{lab:>16s}' for lab in labels[pos:pos + w]))
            pos += w
        for s in range(D.nsites):
            pos = 0
            for w in _ROWS[k]:
                lines.append(' '.join(f'{values[_label_to_n(lab)][s]:16.6E}' for lab in labels[pos:pos + w]))
                pos += w
        lines.append('')
    form = 'traceless' if traceless else 'primitive'
    lines.append(' ' + '-' * 100)
    if D.nsites == 1:
        lines.append((f' {form} form@,   origin: ' + ' '.join(f'{x:.8f}' for x in D.origins[0] * BOHR)).rjust(100))
    else:
        lines.append(f' {form} form@'.rjust(100))
    lines += ['', '', ' Structure', ' ---------', '']
    lines += [f' {s:<10s} {x:14.8f} {y:14.8f} {z:14.8f}' for s, (x, y, z) in zip(D.symbols, D.structure)]
    lines.append('')
    if D.origins.shape != D.structure.shape or not np.allclose(D.origins, D.structure):
        lines += [' Origins', ' -------', '']
        lines += [f' {"X":<10s} {x:14.8f} {y:14.8f} {z:14.8f}' for x, y, z in D.origins]
        lines.append('')
    return '\n'.join(lines) + '\n'


def read_clmb(filename, name=None, kind=''):
    """Read a distribution in the coulomb format of Coulomb.py/LIBBBG (e.g. CAMM, ChelpG, SolCAMM, SolMMM files).

    Moments in traceless (Buckingham) form are converted to equivalent primitive moments (Theta * 2/3,
    Omega * 2/5, Phi * 8/35); these have zero traces and give the same potential and interaction energies.
    For a one-centre set (molecular moments) the origin is read from the 'form@' line (angstrom)."""
    text = open(filename).read().splitlines()
    pos = {}
    for i, line in enumerate(text):
        for k, t in enumerate(_TITLES):
            if line.strip().startswith(f'Distributed {t}-order property'):
                pos[k] = i
    if 0 not in pos:
        raise ValueError(f'{filename}: not a coulomb-format file')

    def numbers(i):
        out = []
        while i < len(text) and text[i].strip() and not text[i].strip().startswith('---'):
            try:
                out.append([float(v) for v in text[i].split()])
            except ValueError:                  # header line with component labels
                pass
            i += 1
        return out, i

    q, _ = numbers(pos[0] + 3)
    q = np.array([r[0] for r in q])
    ns = len(q)
    kmax = max(pos)
    idx = all_indices(kmax)
    M = np.zeros((ns, len(idx)))
    M[:, 0] = q
    for k in range(1, kmax + 1):
        rows, _ = numbers(pos[k] + 3)
        flat = np.array([v for r in rows for v in r]).reshape(ns, -1)
        for c, lab in enumerate(_CLMB[k]):
            M[:, idx.index(_label_to_n(lab))] = flat[:, c]
    traceless, origin1 = False, None
    for line in text:
        if 'form@' in line:
            traceless = line.split()[0] == 'traceless'
            if 'origin:' in line:
                origin1 = np.array([float(v) for v in line.split('origin:')[1].split()]) / BOHR
    if traceless:
        for k in (2, 3, 4):
            for n in multi_indices(k):
                if n in idx:
                    M[:, idx.index(n)] /= _BUCKINGHAM[k]

    def block(title):
        for i, line in enumerate(text):
            if line.strip() == title:
                j, sym, xyz = i + 3, [], []
                while j < len(text) and text[j].strip():
                    w = text[j].split()
                    sym.append(w[0])
                    xyz.append([float(v) for v in w[1:4]])
                    j += 1
                return sym, np.array(xyz)
        return None, None

    symbols, structure = block('Structure')
    _, origins = block('Origins')
    if origins is None:
        origins = (np.repeat(origin1[None], ns, axis=0) if origin1 is not None and ns == 1
                   else structure)
    if structure is None:
        structure, symbols = origins, None
    D = DMTP(origins, M, idx, structure, symbols,
             name if name is not None else next((l.strip(' -') for l in text if l.strip().startswith('---')
                                                 and l.strip().endswith('---')), ''), kind)
    D.info['traceless_input'] = traceless
    return D
