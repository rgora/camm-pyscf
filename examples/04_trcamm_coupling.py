"""Coulomb coupling of the pi->pi* transitions of two stacked ethylenes from transition CAMM (TrCAMM),
compared with the exact Coulomb integral of the two transition densities.

Run:  python 04_trcamm_coupling.py
"""
import numpy as np
from pyscf import gto, dft, tdscf
import camm_pyscf as cp

ethylene = 'C 0 0 0.667; C 0 0 -0.667; H 0 0.923 1.238; H 0 -0.923 1.238; H 0 0.923 -1.238; H 0 -0.923 -1.238'


def bright_state(mol):
    mf = dft.RKS(mol, xc='camb3lyp').run()
    td = tdscf.TDDFT(mf)
    td.nstates = 4
    td.kernel()
    n = int(np.argmax(td.oscillator_strength()))                    # the pi->pi* state
    return cp.transition_dm(td, n)


for d in (3.5, 4.5, 6.0, 8.0):                                       # stacking distance along x (angstrom)
    mol_a = gto.M(atom=ethylene, basis='6-31+g*', verbose=0)
    mol_b = gto.M(atom=ethylene, basis='6-31+g*', verbose=0)
    mol_b.set_geom_(mol_b.atom_coords(unit='angstrom') + [d, 0, 0])
    t_a, t_b = bright_state(mol_a), bright_state(mol_b)
    T_a, idx = cp.camm(mol_a, t_a, nuclear=False)                    # TrCAMM: no nuclear term
    T_b, _ = cp.camm(mol_b, t_b, nuclear=False)
    v_trcamm = np.cumsum(cp.multipole_energy(mol_a.atom_coords(), T_a, idx, mol_b.atom_coords(), T_b, idx, lmax=4))[-1]
    v_exact = cp.exact_elst(mol_a, t_a, mol_b, t_b)['ee']           # electron-electron part only
    # the phase of each transition density is arbitrary, so only |V| is meaningful
    print(f'd = {d:.1f} A   |V_Coul| exact {abs(v_exact) * 219474.63:8.2f}   TrCAMM (R^-5) {abs(v_trcamm) * 219474.63:8.2f} cm^-1')
