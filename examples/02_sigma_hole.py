"""Scalar relativistic effect on the sigma hole of CF3I: NR vs spin-free X2C densities.

The electrostatic potential is evaluated on the C-I axis where the density drops to 0.001 a.u., from the exact
density and from the CAMM.  Both calculations use the same basis set, with the iodine basis uncontracted: the
x2c-SVPall contraction is optimised for the relativistic Hamiltonian and is not appropriate for the
non-relativistic reference.  Finally, the effect of the picture-change transformation of the operators is shown.

Run:  python 02_sigma_hole.py      (a few minutes)
"""
import numpy as np
from pyscf import gto, dft
import camm_pyscf as cp

HK = 627.509474
geometry = '''C 0.000 0.000 0.000; I 0.000 0.000 2.150
              F 1.253 0.000 -0.446; F -0.627 1.085 -0.446; F -0.627 -1.085 -0.446'''
basis = {'C': 'x2c-svpall', 'F': 'x2c-svpall', 'I': gto.uncontract(gto.basis.load('x2c-svpall', 'I'))}
mol = gto.M(atom=geometry, basis=basis, verbose=0)
r = mol.atom_coords()
u = (r[1] - r[0]) / np.linalg.norm(r[1] - r[0])          # C -> I direction


def sigma_hole_point(dm):
    """Point on the C-I axis beyond I where rho = 0.001 a.u. (bisection)."""
    rho = lambda t: dft.numint.eval_rho(mol, dft.numint.eval_ao(mol, (r[1] + u * t)[None]), dm)[0]
    lo, hi = 2.0, 8.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if rho(mid) > 1e-3 else (lo, mid)
    return r[1] + u * 0.5 * (lo + hi)


results = {}
for label in ('NR', 'sfX2C'):
    mf = dft.RKS(mol, xc='pbe0')
    if label == 'sfX2C':
        mf = mf.x2c()                                     # spin-free exact two-component Hamiltonian
    mf.run()
    dm = mf.make_rdm1()
    M, idx = cp.camm(mol, dm)
    P = sigma_hole_point(dm)
    v_exact = cp.electrostatic_potential(mol, dm, P)[0]
    v_camm = np.cumsum(cp.multipole_potential(r, M, idx, P), axis=0)[-1, 0]
    q, mu, theta = cp.axial_components(M, idx, 1, u)
    results[label] = (mf, v_exact, v_camm)
    print(f'{label:6s} V_sigma exact {v_exact * HK:6.2f}  CAMM {v_camm * HK:6.2f} kcal/mol/e   '
          f'I: q {q:+.3f}  mu_u {mu:+.3f}  Theta_uu {theta:+.3f} a.u.')

dv = (results['sfX2C'][1] - results['NR'][1]) * HK
dv_camm = (results['sfX2C'][2] - results['NR'][2]) * HK
print(f'relativistic increase of V_sigma: exact {dv:+.2f}, CAMM {dv_camm:+.2f} kcal/mol/e')

# picture change: atomic moments of I with transformed operators (numerical quadrature, takes a while)
mf = results['sfX2C'][0]
M0, idx = cp.camm(mol, mf.make_rdm1())
M1, _ = cp.camm_picture_change(mf, atoms=[1], grid_level=5)
d = M1[1] - M0[1]
for k in range(5):
    cols = [c for c, n in enumerate(idx) if sum(n) == k]
    print(f'picture-change correction to the rank-{k} moments of I: max |dM| = {np.abs(d[cols]).max():.1e} a.u.')
# the corrections of ranks 2 and 4 (about 1e-3 a.u.) are isotropic (trace) parts of the non-traceless moments,
# which do not contribute to the potential outside the molecule; the traceless components change by < 1e-5 a.u.
print('change of Theta_uu of I:', cp.axial_components(M1, idx, 1, u)[2] - cp.axial_components(M0, idx, 1, u)[2])
