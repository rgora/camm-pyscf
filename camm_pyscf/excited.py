"""Excited-state and transition density matrices from PySCF TDDFT/TDA (closed-shell singlets).

The CAMM of an excited state are obtained by passing P0 + dP to camm(), where P0 is the ground-state density
matrix and dP one of the difference density matrices below; TrCAMM by passing transition_dm() to camm() with
nuclear=False.

Normalisation of PySCF for restricted singlets: sum(X^2 - Y^2) = 1/2, X and Y of shape (nocc, nvir).
"""
from types import SimpleNamespace

import numpy as np
from pyscf import dft
from pyscf.scf import cphf


def _xy(td, state):
    x, y = td.xy[state]
    if np.ndim(y) == 0:                     # TDA: Y = 0
        y = np.zeros_like(x)
    return np.asarray(x), np.asarray(y)


def _occupied_virtual(mf):
    nocc = int((mf.mo_occ > 0).sum())
    return mf.mo_coeff[:, :nocc], mf.mo_coeff[:, nocc:], nocc


def tddft_unrelaxed_ddm(td, state):
    """Unrelaxed difference density matrix (spin-summed, AO) of the singlet `state` (0-based).

    dP = C_v (XX^T + YY^T)_vv C_v^T - C_o (X^T X + Y^T Y)_oo C_o^T,  written with X+Y and X-Y.
    """
    orbo, orbv, _ = _occupied_virtual(td._scf)
    x, y = _xy(td, state)
    xpy, xmy = (x + y).T, (x - y).T                       # (nvir, nocc)
    dvv = xpy @ xpy.T + xmy @ xmy.T
    doo = -(xpy.T @ xpy) - (xmy.T @ xmy)
    return orbo @ doo @ orbo.T + orbv @ dvv @ orbv.T


def tddft_relaxed_ddm(td, state, cphf_tol=1e-9, max_cycle=50):
    """Z-vector relaxed difference density matrix (spin-summed, AO) of the singlet `state` (RHF/RKS reference).

    The equations are those of the analytic TDDFT gradient (Furche & Ahlrichs, J. Chem. Phys. 117, 7433 (2002)),
    as implemented in pyscf.grad.tdrks.grad_elec: the relaxed density is the unrelaxed one plus the symmetrised
    orbital-relaxation (Z-vector) term.  The expectation value Tr[(P0 + dP) r] equals the finite-field derivative
    dE_n/dF (tests/test_excited.py).  Works with density fitting; no gradient integrals are needed.
    """
    from pyscf.grad.tdrks import _contract_xc_kernel
    mf = td._scf
    mol = mf.mol
    orbo, orbv, nocc = _occupied_virtual(mf)
    mo, mo_e, occ = mf.mo_coeff, mf.mo_energy, mf.mo_occ
    nvir = mo.shape[1] - nocc
    x, y = _xy(td, state)
    xpy, xmy = (x + y).reshape(nocc, nvir).T, (x - y).reshape(nocc, nvir).T
    dvv = xpy @ xpy.T + xmy @ xmy.T
    doo = -(xpy.T @ xpy) - (xmy.T @ xmy)
    dmxpy = orbv @ xpy @ orbo.T                            # (X+Y) and (X-Y) in the AO basis
    dmxmy = orbv @ xmy @ orbo.T
    dmzoo = orbo @ doo @ orbo.T + orbv @ dvv @ orbv.T      # unrelaxed difference density

    # exchange-correlation kernel contributions (DFT only)
    if isinstance(mf, dft.rks.KohnShamDFT):
        tdg = SimpleNamespace(mol=mol, base=SimpleNamespace(_scf=mf))     # the minimum _contract_xc_kernel needs
        ni = mf._numint
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, mol.spin)
        hybrid = ni.is_hybrid_xc(mf.xc)
        f1vo, f1oo, _, k1ao = _contract_xc_kernel(tdg, mf.xc, dmxpy, dmzoo, True, True, True, 4000)
        f1vo, f1oo, k1ao = f1vo[0], f1oo[0], k1ao[0]
    else:                                                  # Hartree-Fock (CIS / TDHF)
        omega, alpha, hyb, hybrid = 0.0, 1.0, 1.0, True
        f1vo = f1oo = k1ao = 0.0

    # right-hand side of the Z-vector equations, W_vo
    if hybrid:
        vj, vk = mf.get_jk(mol, (dmzoo, dmxpy + dmxpy.T, dmxmy - dmxmy.T), hermi=0)
        vk = vk * hyb
        if omega != 0:                                     # range-separated hybrids
            vk += mf.get_k(mol, (dmzoo, dmxpy + dmxpy.T, dmxmy - dmxmy.T), hermi=0, omega=omega) * (alpha - hyb)
        veff0doo = vj[0] * 2 - vk[0] + f1oo + k1ao * 2
        wvo = orbv.T @ veff0doo @ orbo * 2
        vp = mo.T @ (vj[1] * 2 - vk[1] + f1vo * 2) @ mo
        wvo -= np.einsum('ki,ai->ak', vp[:nocc, :nocc], xpy) * 2
        wvo += np.einsum('ac,ai->ci', vp[nocc:, nocc:], xpy) * 2
        vm = mo.T @ (-vk[2]) @ mo
        wvo -= np.einsum('ki,ai->ak', vm[:nocc, :nocc], xmy) * 2
        wvo += np.einsum('ac,ai->ci', vm[nocc:, nocc:], xmy) * 2
    else:                                                  # pure functionals
        vj = mf.get_j(mol, (dmzoo, dmxpy + dmxpy.T), hermi=1)
        veff0doo = vj[0] * 2 + f1oo + k1ao * 2
        wvo = orbv.T @ veff0doo @ orbo * 2
        vp = mo.T @ (vj[1] * 2 + f1vo * 2) @ mo
        wvo -= np.einsum('ki,ai->ak', vp[:nocc, :nocc], xpy) * 2
        wvo += np.einsum('ac,ai->ci', vp[nocc:, nocc:], xpy) * 2

    # Z-vector (coupled-perturbed) equations
    vresp = mf.gen_response(singlet=None, hermi=1)

    def fvind(z):
        d = orbv @ (z.reshape(nvir, nocc) * 2) @ orbo.T
        return (orbv.T @ vresp(d + d.T) @ orbo).ravel()

    z1 = cphf.solve(fvind, mo_e, occ, wvo, max_cycle=max_cycle, tol=cphf_tol)[0]
    z1ao = orbv @ z1.reshape(nvir, nocc) @ orbo.T
    return dmzoo + 0.5 * (z1ao + z1ao.T)


def transition_dm(td, state):
    """Spin-summed transition density matrix <0|rho|n> (AO) of the singlet `state`, in the normalisation that
    reproduces td.transition_dipole()."""
    orbo, orbv, _ = _occupied_virtual(td._scf)
    x, y = _xy(td, state)
    return np.sqrt(2.0) * orbo @ (x + y) @ orbv.T
