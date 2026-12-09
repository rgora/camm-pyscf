"""Electrostatics of an excited molecule: formaldehyde (n->pi* state) ... water, CAMM vs exact.

Relaxed (Z-vector) and unrelaxed TDDFT difference densities of formaldehyde are added to the ground-state
density; water stays in its ground state.

Run:  python 03_excited_state.py
"""
import numpy as np
from pyscf import gto, dft, tdscf
import camm_pyscf as cp

HK = 627.509474
h2co = gto.M(atom='C 0 0 0; O 0 0 1.205; H 0 0.94 -0.59; H 0 -0.94 -0.59', basis='def2-svp', verbose=0)
water = gto.M(atom='O 0 0 4.15; H 0 0 3.19; H 0 0.93 4.39', basis='def2-svp', verbose=0)   # O-H...O=C, O...O 2.95 A

mf = dft.RKS(h2co, xc='camb3lyp').run()
td = tdscf.TDDFT(mf)
td.nstates = 3
td.kernel()
dm_w = dft.RKS(water, xc='camb3lyp').run().make_rdm1()
M_w, idx = cp.camm(water, dm_w)

p0 = mf.make_rdm1()
densities = {'S0': p0,
             'S1 unrelaxed': p0 + cp.tddft_unrelaxed_ddm(td, 0),
             'S1 relaxed': p0 + cp.tddft_relaxed_ddm(td, 0)}
print(f'S1 excitation energy {td.e[0] * 27.2114:.2f} eV')
for label, dm in densities.items():
    M, _ = cp.camm(h2co, dm)
    e_camm = np.cumsum(cp.multipole_energy(h2co.atom_coords(), M, idx, water.atom_coords(), M_w, idx, lmax=4))[-1]
    e_exact = cp.exact_elst(h2co, dm, water, dm_w)['total']
    print(f'{label:13s}  q(O) {M[1, 0]:+.3f}   E_elst exact {e_exact * HK:7.3f}  CAMM {e_camm * HK:7.3f} kcal/mol')
