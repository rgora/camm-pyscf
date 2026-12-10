# Changelog

## Unreleased
* Documentation: `docs/Theory.md` (definitions and formulas of all models) and `docs/References.md`.

## 0.2.1 (2026-12-10)
* `camm` and `cabmm` compute the moment integrals only for the rows (and, for bonds, the columns) of the
  basis functions of the atom or bond in question (`shls_slice`).  The total integral cost is now that of one
  set of moment integrals; about 30 times faster for a 32-atom molecule.

## 0.2.0 (2026-12-10)
* `DMTP` objects for distributed multipoles: rigid transformations (rotation of the Cartesian moment tensors,
  translation, Kabsch superposition onto a new structure), recentring, molecular moments, potentials,
  `interaction(A, B)` resolved by R^-(L+1) (Coulomb couplings for transition sets) and `rigid_scan`.
* New models: `cabmm` (cumulative atomic and bond multipole moments), `lmtp` (localized orbital multipoles,
  Boys/Pipek-Mezey/Edmiston-Ruedenberg), `esp_charges` (Merz-Kollman ESP charges; TrESP for transition
  densities with `nuclear=False`); `camm_dmtp` wraps `camm`.
* Reading and writing the 'coulomb' format of Coulomb.py/LIBBBG (`read_clmb`, `DMTP.write_clmb`), primitive
  and traceless forms, so that existing distributions (CAMM, ChelpG, SolCAMM, SolCHELPG, SolMMM) can be used;
  lossless `.npz` files (`DMTP.save`, `DMTP.load`).
* `electrostatic_potential(..., nuclear=False)` for densities without nuclei.

## 0.1.0 (2026-12-09)
First public version: CAMM/TrCAMM, multipole and exact electrostatic energies and potentials, relaxed and
unrelaxed TDDFT densities, spinor CAMM for two-component X2C, picture-change-corrected CAMM for sfX2C.
