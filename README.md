# camm-pyscf

[![DOI](https://zenodo.org/badge/github/1490077383.svg)](https://doi.org/10.5281/zenodo.25016582)

Cumulative atomic multipole moments (CAMM) and transition CAMM (TrCAMM) for densities computed with
[PySCF](https://pyscf.org): ground and excited states (TDDFT/TDA), spin-free X2C and two-component
(spin-orbit) relativistic densities.

CAMM (Sokalski & Poirier 1983; Sokalski & Sawaryn 1987) partition the one-particle density matrix in the
Mulliken way and expand each atomic contribution about its own nucleus. The resulting Cartesian moments reproduce
the molecular moments exactly and give a compact atom-centred model of the electrostatic potential and of the
electrostatic interaction energy.

## Documentation

- [Theory](docs/Theory.md): CAMM (moments about the nuclei and the equivalent additive-moment recursion),
  multipole interaction energies and couplings, CABMM, LMTP, ESP/TrESP charges, rigid transformations,
  traceless moments and relativistic densities.
- [Molecular multipoles and CAMM](https://rgora.github.io/camm/) — an interactive tutorial comparing
  the one-centre expansion, CAMM and Stone DMA with the electrostatic potential of water computed in PySCF.
- [References](docs/References.md): citation of the software and of the method papers.

## Features

| function | purpose |
|---|---|
| `camm(mol, dm, kmax=4, nuclear=True)` | CAMM up to rank 4 from any AO density matrix; `nuclear=False` with a transition density gives TrCAMM |
| `multipole_energy(cA, MA, idx, cB, MB, idx, lmax)` | interaction energy of two sets of moments, resolved into the R⁻¹ … R⁻⁽ˡᵐᵃˣ⁺¹⁾ terms |
| `multipole_potential(coords, M, idx, points)` | potential of a set of moments at given points |
| `exact_elst(molA, dmA, molB, dmB)` | exact electrostatic energy of two monomer densities (no multipole expansion) |
| `electrostatic_potential(mol, dm, points)` | exact electrostatic potential of a molecule |
| `tddft_relaxed_ddm`, `tddft_unrelaxed_ddm`, `transition_dm` | Z-vector relaxed and unrelaxed difference densities and transition densities of singlet TDDFT/TDA states |
| `camm_spinor(mol, dm)` | CAMM from a two-component spinor density (e.g. `pyscf.x2c.UKS`) |
| `camm_picture_change(mf)`, `potential_picture_change(mf, points)` | CAMM and potentials with picture-change-transformed operators for sfX2C densities |
| `molecular_moments`, `axial_components`, `dipole_from_dm` | utilities |

### Distributed multipole objects (0.2.0)

| function / class | purpose |
|---|---|
| `camm_dmtp(mol, dm, nuclear=True)` | CAMM or TrCAMM as a `DMTP` object |
| `cabmm(mol, dm, bonds=None)` | cumulative atomic and bond multipole moments (bonds detected from covalent radii by default) |
| `lmtp(mf, method='boys')` | localized molecular orbital multipoles (orbital densities about their centroids + nuclear charges) |
| `esp_charges(mol, dm, nuclear=True, dipole=False)` | Merz–Kollman ESP charges; with a transition density and `nuclear=False`: TrESP |
| `DMTP.transformed / translated / rotated / superimposed` | rigid motion of a set (structure, sites and moment tensors) |
| `interaction(A, B, lmax)` | interaction energy of two sets resolved by R⁻⁽ᴸ⁺¹⁾; for two transition sets the Coulomb coupling |
| `rigid_scan(A, B, frames)` | interaction along a series of rigid displacements/rotations of B |
| `DMTP.potential`, `DMTP.molecular_moments`, `DMTP.recentered` | potential, total moments, change of expansion points |
| `read_clmb`, `DMTP.write_clmb`, `DMTP.save`, `DMTP.load` | 'coulomb' format of Coulomb.py/LIBBBG (primitive or traceless), `.npz` |

All models are computed in one step about their own expansion points (atoms, bond midpoints, orbital
centroids). A `DMTP` computed once can be moved rigidly and made to interact with any other set, e.g.

```python
A = cp.camm_dmtp(mol_a, t_a, nuclear=False)               # TrCAMM of molecule A
B = cp.camm_dmtp(mol_b, t_b, nuclear=False)
frames = [(cp.rotation_matrix([1, 0, 0], np.radians(a)), [7.5, 0, 0]) for a in range(0, 181, 15)]
V = cp.rigid_scan(A, B, frames).sum(axis=1) * cp.HARTREE2CM  # Coulomb coupling, cm^-1
```

Distributions stored in the 'coulomb' format (for example solvatochromic parameter sets such as SolCAMM,
SolCHELPG or SolMMM) are read into the same objects, placed on a solute structure with `superimposed` and made
to interact with the multipoles of the environment. `interaction()` then evaluates the multipole coupling
expression with the parameters in place of the moments; the units of the result are those of the parameters.

Limitations: atom-centred charges (ESP, TrESP) cannot represent a transition dipole perpendicular to a planar
molecule (e.g. the lowest transition of water); TrCAMM do not have this problem.

All quantities are in atomic units. Moment components are labelled by Cartesian exponents `(kx, ky, kz)`; the
columns of a moment array follow `all_indices(kmax)`. The moments are non-traceless and carry no 1/n! factors.

## Installation

```bash
pip install git+https://github.com/rgora/camm-pyscf
# or, from a clone:
pip install -e .
```

Requirements: Python ≥ 3.9, PySCF ≥ 2.6 (tested with 2.15.1), NumPy, SymPy (derivatives of 1/R).

## Quick start

```python
from pyscf import gto, dft
import camm_pyscf as cp

a = gto.M(atom='O -1.551 -0.115 0; H -1.934 0.763 0; H -0.600 0.041 0', basis='def2-tzvp')
b = gto.M(atom='O 1.351 0.111 0; H 1.680 -0.374 -0.759; H 1.680 -0.374 0.759', basis='def2-tzvp')
da = dft.RKS(a, xc='pbe0').run().make_rdm1()
db = dft.RKS(b, xc='pbe0').run().make_rdm1()

Ma, idx = cp.camm(a, da)
Mb, _ = cp.camm(b, db)
E = cp.multipole_energy(a.atom_coords(), Ma, idx, b.atom_coords(), Mb, idx, lmax=4)
print(E.cumsum() * 627.5095)                         # kcal/mol, truncated after R^-1 ... R^-5
print(cp.exact_elst(a, da, b, db)['total'] * 627.5095)
```

More in [`examples/`](examples): water dimer, sigma hole of CF₃I with NR and sfX2C densities, an excited
molecule interacting with water, the TrCAMM Coulomb coupling of two ethylenes, and rigid scans with CAMM,
CABMM, LMTP, ESP, TrCAMM and TrESP (`05_rigid_scan.py`).

## Notes on relativistic densities

* **Same basis set for NR and X2C.** The contraction coefficients of the `x2c-*all` basis sets are optimised for
  the relativistic Hamiltonian. In a non-relativistic calculation they describe the core poorly (for Ru the NR
  energy is too high by about 60 E_h), which distorts the valence density. To compare NR and sfX2C densities,
  uncontract the basis set of the heavy atoms (`gto.uncontract`). For sfX2C alone the original contraction and
  the uncontracted set give practically the same potentials and electrostatic energies.
* **Picture change.** Property operators should strictly be transformed like the X2C Hamiltonian
  (Kellö & Sadlej 1998). `camm_picture_change` does this for the moment operators. The small-component blocks
  of the higher moments are obtained by numerical quadrature. For I, At, Pt and Au we found:
  * corrections to the atomic charges, dipoles and traceless quadrupoles below 10⁻⁵ a.u.;
  * slightly larger changes only in the isotropic (trace) parts of the second and fourth moments, which do not
    contribute to the potential outside the molecule;
  * corrections to the potentials outside the molecule below 10⁻³ kcal mol⁻¹ e⁻¹.

  Plain `camm` is therefore normally sufficient.
* **ECP.** For atoms with effective core potentials the nuclear term uses the effective charge. Small-core ECPs
  reproduce part of the scalar relativistic effect; we recommend all-electron relativistic densities when these
  effects are of interest.

## Tests

```bash
pytest tests
```

The tests check that:

* the CAMM reproduce the molecular dipole and second moments exactly;
* the multipole energy converges to the exact electrostatic energy;
* the relaxed TDDFT/TDA density reproduces the finite-field derivative of the excited-state energy;
* the transition density reproduces the transition dipole of PySCF;
* the picture-change CAMM reproduce PySCF's picture-change-corrected dipole;
* the spinor CAMM sum to the molecular moments;
* rigidly transformed CAMM equal the CAMM of the transformed molecule;
* CABMM, LMTP and CAMM give the same molecular moments, and CABMM without bonds equal CAMM;
* ESP charges reproduce the total charge (and dipole, if constrained); TrCAMM and TrESP couplings approach the
  exact Coulomb coupling of two transition densities;
* distributions survive a round trip through the 'coulomb' format (primitive and traceless) and `.npz` files.

## Citing

If you use this code, please cite the CAMM papers and this software (see [`CITATION.cff`](CITATION.cff)):

* R. W. Góra, B. Błasiak, *camm-pyscf: cumulative atomic multipole moments for PySCF densities*, Zenodo (2026),
  doi:[10.5281/zenodo.25016582](https://doi.org/10.5281/zenodo.25016582)

* W. A. Sokalski, R. A. Poirier, *Chem. Phys. Lett.* **98**, 86 (1983), doi:10.1016/0009-2614(83)80208-5
* W. A. Sokalski, A. Sawaryn, *J. Chem. Phys.* **87**, 526 (1987), doi:10.1063/1.453600
* for ESP and TrESP charges: B. H. Besler, K. M. Merz, P. A. Kollman, *J. Comput. Chem.* **11**, 431 (1990),
  doi:10.1002/jcc.540110404; M. E. Madjet, A. Abdurahman, T. Renger, *J. Phys. Chem. B* **110**, 17268 (2006),
  doi:10.1021/jp0615398
* Q. Sun et al., *J. Chem. Phys.* **153**, 024109 (2020) (PySCF), doi:10.1063/5.0006074

## License

Apache License 2.0 (the same as PySCF); see [`LICENSE`](LICENSE).
