"""Atomic charges fitted to the electrostatic potential (ESP) and transition charges (TrESP).

The potential of the density (with or without nuclei) is computed on points in shells around the molecule
(Merz-Kollman/Singh-Kollman scheme: spheres of 1.4, 1.6, 1.8 and 2.0 x the van der Waals radii, about one
point per square angstrom, points inside any of the scaled spheres removed) and atomic charges are fitted by
least squares with the total charge (and optionally the dipole moment) constrained.

With a transition density and nuclear=False the charges are TrESP charges (Madjet, Abdurahman, Renger,
J. Phys. Chem. B 110, 17268 (2006)); their total is zero and their interaction gives the Coulomb coupling.
"""
import numpy as np
from pyscf.data import radii

from .dmtp import DMTP, BOHR
from .interaction import electrostatic_potential

SHELLS = (1.4, 1.6, 1.8, 2.0)


def _sphere(n):
    """n nearly uniform points on the unit sphere (Fibonacci lattice)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)])


def esp_points(mol, shells=SHELLS, density=1.0, vdw=None):
    """Fitting points (bohr) on scaled van der Waals spheres; density in points per square angstrom.

    vdw: optional array of radii (bohr) replacing pyscf.data.radii.VDW."""
    r = mol.atom_coords()
    rad = radii.VDW[mol.atom_charges()] if vdw is None else np.asarray(vdw, float)
    pts = []
    for s in shells:
        R = s * rad
        for a in range(mol.natm):
            n = max(int(4 * np.pi * (R[a] * BOHR) ** 2 * density), 10)
            p = r[a] + R[a] * _sphere(n)
            d = np.linalg.norm(p[:, None] - r[None], axis=2)
            pts.append(p[np.all(d >= R[None] - 1e-10, axis=1)])
    return np.vstack(pts)


def potential(mol, dm, points, nuclear=True, blksize=2000):
    """Exact potential of the density matrix (and nuclei if nuclear) at points, in blocks of points."""
    out = np.empty(len(points))
    for p0 in range(0, len(points), blksize):
        out[p0:p0 + blksize] = electrostatic_potential(mol, dm, points[p0:p0 + blksize], nuclear=nuclear)
    return out


def esp_charges(mol, dm, nuclear=True, points=None, dipole=False, restraint=0.0, name=''):
    """Atomic charges fitted to the electrostatic potential.

    Parameters
    ----------
    mol, dm : molecule and AO density matrix (a transition density with nuclear=False gives TrESP)
    nuclear : include the nuclear charges
    points : fitting points (bohr); default esp_points(mol)
    dipole : also constrain the dipole moment of the charges to that of the density
    restraint : weight of a harmonic restraint of the charges towards zero (0 = plain ESP fit)

    Returns a DMTP of charges at the atoms; info holds the points, the RRMS error of the fitted potential
    and the constraints used.
    """
    dm = 0.5 * (dm + dm.T)
    pts = esp_points(mol) if points is None else np.atleast_2d(points)
    V = potential(mol, dm, pts, nuclear=nuclear)
    r = mol.atom_coords()
    A = 1.0 / np.linalg.norm(pts[:, None] - r[None], axis=2)              # (npts, natm)
    n = mol.natm
    total = (mol.atom_charges().sum() if nuclear else 0.0) - np.einsum('rs,rs->', dm, mol.intor('int1e_ovlp'))
    C, d = [np.ones(n)], [total]
    if dipole:
        with mol.with_common_orig((0.0, 0.0, 0.0)):
            mu = -np.einsum('xrs,rs->x', mol.intor('int1e_r'), dm)
        if nuclear:
            mu += mol.atom_charges() @ r
        C += list(r.T)
        d += list(mu)
    C, d = np.array(C), np.array(d)
    nc = len(C)
    K = np.zeros((n + nc, n + nc))
    K[:n, :n] = A.T @ A + restraint * np.eye(n)
    K[:n, n:] = C.T
    K[n:, :n] = C
    rhs = np.concatenate([A.T @ V, d])
    q = np.linalg.lstsq(K, rhs, rcond=None)[0][:n]
    resid = A @ q - V
    D = DMTP(r, q[:, None], [(0, 0, 0)], structure=r, symbols=[mol.atom_symbol(a) for a in range(n)],
             name=name, kind='ESP' if nuclear else 'TrESP')
    D.info.update(points=pts, rrms=float(np.sqrt(np.sum(resid ** 2) / np.sum(V ** 2))),
                  rms=float(np.sqrt(np.mean(resid ** 2))), total_charge=float(total), dipole_constrained=dipole)
    return D
