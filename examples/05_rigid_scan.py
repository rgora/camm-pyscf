"""Rigid scans with distributed multipole objects (DMTP).

1. Water dimer: electrostatic energy along the O...O distance from CAMM, CABMM, LMTP and ESP charges,
   compared with the exact electrostatic energy of the two monomer densities (rigid translation keeps the
   AO density matrix, so the exact energy needs no new SCF).
2. Two ethylenes: Coulomb coupling of the pi->pi* transitions from TrCAMM and TrESP while one molecule is
   rotated about the stacking axis (cos-like dependence on the angle between the transition dipoles).

The monomer calculations are done once; every point of the scans only moves the DMTP objects.
Run:  python 05_rigid_scan.py
"""
import numpy as np
from pyscf import gto, dft, tdscf
import camm_pyscf as cp

# ------------------------------------------------------------------------------------------- 1. water dimer
donor = gto.M(atom='O -1.551 -0.115 0; H -1.934 0.763 0; H -0.600 0.041 0', basis='def2-tzvp', verbose=0)
acceptor = gto.M(atom='O 1.351 0.111 0; H 1.680 -0.374 -0.759; H 1.680 -0.374 0.759', basis='def2-tzvp',
                 verbose=0)
mf_d = dft.RKS(donor, xc='pbe0').run()
mf_a = dft.RKS(acceptor, xc='pbe0').run()
dm_d, dm_a = mf_d.make_rdm1(), mf_a.make_rdm1()

models = {
    'CAMM': (cp.camm_dmtp(donor, dm_d), cp.camm_dmtp(acceptor, dm_a)),
    'CABMM': (cp.cabmm(donor, dm_d), cp.cabmm(acceptor, dm_a)),
    'LMTP': (cp.lmtp(mf_d), cp.lmtp(mf_a)),
    'ESP': (cp.esp_charges(donor, dm_d), cp.esp_charges(acceptor, dm_a)),
}
oo = acceptor.atom_coords()[0] - donor.atom_coords()[0]
u = oo / np.linalg.norm(oo)
shifts = [s * u for s in np.arange(0.0, 6.01, 1.0)]                 # bohr, along O...O

print('water dimer, E_elst (kcal/mol) vs R(O...O)')
print(f'{"R/A":>6s} {"exact":>9s}' + ''.join(f'{m:>9s}' for m in models))
scans = {m: cp.rigid_scan(A, B, shifts).sum(axis=1) for m, (A, B) in models.items()}
for i, s in enumerate(shifts):
    moved = acceptor.copy().set_geom_(acceptor.atom_coords() + s, unit='bohr')
    exact = cp.exact_elst(donor, dm_d, moved, dm_a)['total']
    R = np.linalg.norm(oo + s) * cp.dmtp.BOHR
    print(f'{R:6.2f} {exact * cp.HARTREE2KCAL:9.3f}' + ''.join(f'{scans[m][i] * cp.HARTREE2KCAL:9.3f}' for m in models))

# --------------------------------------------------------------------------------------- 2. TrCAMM / TrESP
ethylene = gto.M(atom='C 0 0 0.667; C 0 0 -0.667; H 0 0.923 1.238; H 0 -0.923 1.238; H 0 0.923 -1.238; '
                      'H 0 -0.923 -1.238', basis='6-31+g*', verbose=0)
mf = dft.RKS(ethylene, xc='camb3lyp').run()
td = tdscf.TDDFT(mf)
td.nstates = 4
td.kernel()
t = cp.transition_dm(td, int(np.argmax(td.oscillator_strength())))
trcamm = cp.camm_dmtp(ethylene, t, nuclear=False)
tresp = cp.esp_charges(ethylene, t, nuclear=False)

d = 4.0 / cp.dmtp.BOHR                                               # 4 A stacking distance along x
frames = [(cp.rotation_matrix([1, 0, 0], np.radians(a)), [d, 0, 0]) for a in range(0, 181, 30)]
v_camm = cp.rigid_scan(trcamm, trcamm, frames).sum(axis=1)
v_esp = cp.rigid_scan(tresp, tresp, frames).sum(axis=1)
print('\nethylene pi->pi*, Coulomb coupling (cm^-1) vs twist angle about the stacking axis, d = 4 A')
for a, vc, ve in zip(range(0, 181, 30), v_camm, v_esp):
    print(f'{a:5d} deg   TrCAMM {vc * cp.HARTREE2CM:8.1f}   TrESP {ve * cp.HARTREE2CM:8.1f}')
