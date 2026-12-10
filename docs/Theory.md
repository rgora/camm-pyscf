# Theory

This page defines the distributed multipole models implemented in camm-pyscf and the formulas used to
compute them, to move them and to evaluate their interactions. Atomic units are used throughout. Numbers in
square brackets refer to [References](References.md).

## Notation

A Cartesian moment component is labelled by the multi-index $`\mathbf n=(k,l,m)`$ of rank
$`|\mathbf n|=k+l+m`$. For $`\mathbf n'=(k',l',m')`$, $`\mathbf n'\le\mathbf n`$ means $`k'\le k`$, $`l'\le l`$ and
$`m'\le m`$, and

```math
\binom{\mathbf n}{\mathbf n'}=\binom{k}{k'}\binom{l}{l'}\binom{m}{m'},\qquad
\mathbf r^{\mathbf n}=x^k y^l z^m,\qquad
\mathbf n!=k!\,l!\,m!.
```

$`\mathbf R_a=(X_a,Y_a,Z_a)`$ is the position of nucleus $`a`$ with charge $`Z_a`$ (the effective charge for atoms
described by an ECP), $`\chi_r`$ are the basis functions, $`P_{rs}`$ is the one-particle density matrix in the AO
basis and $`r\in a`$ denotes the functions centred on atom $`a`$. All moments are moments of the total charge
density (nuclei minus electrons), are non-traceless and carry no $`1/\mathbf n!`$ factors. In the code the
components of all ranks $`0\ldots k_\mathrm{max}`$ are stored as the columns of an array ordered as
`all_indices(kmax)`.

## Cumulative atomic multipole moments (CAMM)

CAMM [1](References.md#ref-1), [2](References.md#ref-2) partition the density matrix in the Mulliken way: the product $`\chi_r\chi_s`$ with $`\chi_r`$
centred on atom $`a`$ is assigned to atom $`a`$, so that for a symmetric $`P`$ each mixed product is split half and
half between the two atoms. Each atomic contribution is expanded about its own nucleus. Two equivalent routes
lead to the same moments.

### Method A: moments about the nuclei

The moments of each atom are computed directly with the operator centred on its nucleus,

```math
M^a_{\mathbf n}=Z_a\,\delta_{\mathbf n\mathbf 0}
-\sum_{r\in a}\sum_s P_{sr}\,\langle\chi_s|(\mathbf r-\mathbf R_a)^{\mathbf n}|\chi_r\rangle . \qquad\mathrm{(A)}
```

This is what `camm()` does.

### Method B: additive moments and recursion

The original formulation [1](References.md#ref-1), [2](References.md#ref-2) first computes the *additive* atomic moments about a common origin,

```math
m^a_{\mathbf n}=Z_a\,\mathbf R_a^{\mathbf n}
-\sum_{r\in a}\sum_s P_{sr}\,\langle\chi_s|\mathbf r^{\mathbf n}|\chi_r\rangle ,
```

whose sum over atoms is the molecular moment about that origin, and then removes from each of them the
contributions of the lower moments translated from the origin to the nucleus,

```math
M^a_{\mathbf n}=m^a_{\mathbf n}
-\sum_{\mathbf n'\le\mathbf n,\ \mathbf n'\ne\mathbf n}
\binom{\mathbf n}{\mathbf n'}\mathbf R_a^{\mathbf n-\mathbf n'}M^a_{\mathbf n'} . \qquad\mathrm{(B)}
```

### Equivalence

Writing $`x=(x-X_a)+X_a`$ and using the binomial expansion for $`x^k`$, $`y^l`$ and $`z^m`$,

```math
\mathbf r^{\mathbf n}=\sum_{\mathbf n'\le\mathbf n}\binom{\mathbf n}{\mathbf n'}
\mathbf R_a^{\mathbf n-\mathbf n'}(\mathbf r-\mathbf R_a)^{\mathbf n'} .
```

Substituted into the additive moments, the coefficients leave the matrix elements and the sums over $`r`$
and $`s`$. The nuclear term can be written in the same form, since a point charge has only a monopole about its
own position, $`Z_a\mathbf R_a^{\mathbf n}=\sum_{\mathbf n'}\binom{\mathbf n}{\mathbf n'}\mathbf R_a^{\mathbf n-\mathbf n'}Z_a\delta_{\mathbf n'\mathbf 0}`$. Hence

```math
m^a_{\mathbf n}=\sum_{\mathbf n'\le\mathbf n}\binom{\mathbf n}{\mathbf n'}
\mathbf R_a^{\mathbf n-\mathbf n'}M^a_{\mathbf n'} ,
```

with $`M^a_{\mathbf n'}`$ given by (A). This is the shift-of-origin theorem for the moments of one atom. The
term $`\mathbf n'=\mathbf n`$ has the coefficient 1; moving the remaining terms to the left-hand side gives
exactly (B). The recursion is triangular and starts from $`M^a_{\mathbf 0}=m^a_{\mathbf 0}=q_a`$, so its
solution is unique, and the moments (A) are that solution. The inverse relation gives (B) in closed form,

```math
M^a_{\mathbf n}=\sum_{\mathbf n'\le\mathbf n}\binom{\mathbf n}{\mathbf n'}
(-\mathbf R_a)^{\mathbf n-\mathbf n'}m^a_{\mathbf n'} ,
```

for example $`M^a_{100}=m^a_{100}-X_aq_a`$, $`M^a_{200}=m^a_{200}-2X_am^a_{100}+X_a^2q_a`$ and
$`M^a_{110}=m^a_{110}-X_am^a_{010}-Y_am^a_{100}+X_aY_aq_a`$.

Both routes use the same Mulliken assignment; they differ only in the point about which the operator is
expanded. The conversion to traceless or spherical moments, if needed, is the same in both cases.

### Numerical and computational aspects

In (B) large additive moments, of the order of $`|\mathbf R_a|^{|\mathbf n|}`$, are subtracted from each
other, and the round-off error grows with the distance of the atom from the origin and with the rank. For
water (PBE0/def2-SVP) the largest difference between (A) and (B) is $`3\times10^{-15}`$ with the origin in the
molecule, but $`3\times10^{-9}`$ for rank 4 when the origin is 20 bohr away. Method (A) contains no such
differences and does not depend on the choice of the origin.

The cost of both methods is practically the same. The moment integrals are computed analytically by libcint
for any origin, and for atom $`a`$ only the rows $`r\in a`$ are needed (`shls_slice`), so that summed over atoms
every pair $`(r,s)`$ is computed once, as in a single set of integrals for (B). The translation in (B) costs
$`\mathcal O(N_\mathrm{at}n_\mathrm{comp}^2)`$ operations and is negligible. For C₁₀H₂₂ (32 atoms,
moments up to rank 4) the CAMM take 0.07 s (A) and 0.08 s (B) with def2-SVP, and 0.17 s and 0.22 s with
def2-TZVP.

Other implementations: GAMESS (`$ELMOM IAMM=n`, module `prpamm`) [12](References.md#ref-12) uses (B) with the recursion; the
OEPDev plugin to Psi4 [13](References.md#ref-13), [14](References.md#ref-14), [Coulomb.py (clmb)](https://github.com/globulion/clmb) with [LIBBBG](https://github.com/globulion/libbbg)
and [PyMolecule](https://bitbucket.org/mmqc/pymolecule) use (B) with explicit translation formulas.

### Transition and difference densities

With a transition density matrix $`T_{rs}`$ in place of $`P_{rs}`$ and without the nuclear term
(`nuclear=False`) the same formulas give transition CAMM (TrCAMM). With a difference density matrix
(excited minus ground state) they give the change of the CAMM on excitation; `tddft_relaxed_ddm` and
`tddft_unrelaxed_ddm` provide the relaxed and unrelaxed TDDFT/TDA difference densities.

## Multipole interaction energy

For two sets of moments $`M^a_{\mathbf n}`$ about the sites $`a`$ of A and $`M^b_{\mathbf m}`$ about the sites $`b`$
of B, the Taylor expansion of $`1/|\mathbf R_{ab}+\mathbf r_b-\mathbf r_a|`$ with
$`\mathbf R_{ab}=\mathbf R_b-\mathbf R_a`$ gives

```math
E=\sum_{a\in A}\sum_{b\in B}\sum_{\mathbf n,\mathbf m}
\frac{(-1)^{|\mathbf n|}}{\mathbf n!\,\mathbf m!}\,M^a_{\mathbf n}M^b_{\mathbf m}\,
\partial^{\mathbf n+\mathbf m}\frac{1}{R}\bigg|_{\mathbf R=\mathbf R_{ab}} .
```

Terms with $`|\mathbf n|+|\mathbf m|=L`$ decay as $`R^{-(L+1)}`$; `multipole_energy` and `interaction` return them
separately, so that the cumulative sum gives the energy truncated after $`R^{-1},R^{-2},\ldots`$. With moments
up to rank $`k`$ on both sides the expansion is complete up to $`R^{-(k+1)}`$, i.e. up to $`R^{-5}`$ for the default
$`k=4`$. Non-traceless moments can be used directly, because their trace parts couple to Laplacians of $`1/R`$,
which vanish for $`R\ne0`$. The potential of a set at a point is its interaction with a unit charge.

For two transition sets the same expression gives the Coulombic coupling of the two transitions. The
difference from the exact Coulomb interaction of the two densities (`exact_elst`) is the penetration
contribution, which no multipole expansion can describe.

## Cumulative atomic and bond multipole moments (CABMM)

Multicentre cumulative moments [3](References.md#ref-3) add expansion points at the midpoints of chemical bonds. The products
$`\chi_r\chi_s`$ with $`\chi_r`$ on atom $`a`$ and $`\chi_s`$ on atom $`b`$ are assigned

* to atom $`a`$ if $`b=a`$ or if $`a`$ and $`b`$ are not bonded (half of each mixed product, as in CAMM);
* to the bond $`a`$–$`b`$, expanded about its midpoint $`\mathbf R_{ab}^{\mathrm{mid}}`$, if $`a`$ and $`b`$ are
  bonded (both halves):

```math
M^{ab}_{\mathbf n}=-\sum_{r\in a}\sum_{s\in b}2P_{rs}\,
\langle\chi_r|(\mathbf r-\mathbf R_{ab}^{\mathrm{mid}})^{\mathbf n}|\chi_s\rangle .
```

The nuclear charges remain on the atoms. Bonds are taken from the user or detected from covalent radii
(`find_bonds`). Without bonds CABMM reduce to CAMM, and in all cases the atomic and bond moments together
reproduce the molecular moments up to the highest rank kept.

## Localized molecular orbital multipoles (LMTP)

The occupied orbitals are localized by the Boys [6](References.md#ref-6), Pipek–Mezey [7](References.md#ref-7) or Edmiston–Ruedenberg [8](References.md#ref-8) criterion. The
density of each localized orbital $`\phi_i`$ with occupation $`n_i`$ (2 for closed shells, 1 per spin for
unrestricted wavefunctions) is expanded about its centroid $`\mathbf c_i=\langle\phi_i|\mathbf r|\phi_i\rangle`$,

```math
M^{i}_{\mathbf n}=-n_i\,\langle\phi_i|(\mathbf r-\mathbf c_i)^{\mathbf n}|\phi_i\rangle ,
```

and the nuclear charges form separate sites at the nuclei. The orbital dipoles vanish by construction. Since
localized orbitals extend over the molecule, full integral matrices are needed for each centroid and the cost
grows with the number of occupied orbitals.

## Charges fitted to the electrostatic potential (ESP, TrESP)

The exact potential of the density (with or without the nuclei) is computed at points on spheres of 1.4, 1.6,
1.8 and 2.0 times the van der Waals radii, with about one point per Å² and with the points inside any of
the scaled spheres removed (Merz–Kollman scheme [4](References.md#ref-4), [5](References.md#ref-5)). Atomic charges $`q_a`$ minimise

```math
\sum_i\Big(V_i-\sum_a\frac{q_a}{|\mathbf p_i-\mathbf R_a|}\Big)^2+w\sum_a q_a^2
```

subject to $`\sum_a q_a=Q`$ and, optionally, $`\sum_a q_a\mathbf R_a=\boldsymbol\mu`$, where $`Q`$ and
$`\boldsymbol\mu`$ are the charge and dipole of the density and $`w\ge0`$ an optional restraint. The constrained
problem is solved with Lagrange multipliers. The relative RMS error of the fitted potential is reported in
`info['rrms']`.

With a transition density and `nuclear=False`, $`Q=0`$ and the charges are transition charges from the
electrostatic potential (TrESP) [9](References.md#ref-9), whose interaction gives the Coulombic coupling. Atom-centred charges
cannot represent a transition dipole perpendicular to the plane of a planar molecule (for example the lowest
transition of water); TrCAMM do not have this limitation.

## Rigid transformations and transfer of moments

A set of moments computed once can be moved rigidly with its molecule, which allows scans of interaction
energies or couplings without new quantum-chemical calculations (`DMTP.transformed`, `rigid_scan`). Under
$`\mathbf r\to\mathsf R\mathbf r+\mathbf t`$ the sites move like the atoms and the rank-$`k`$ components form a
symmetric Cartesian tensor that transforms as

```math
T'_{i_1\ldots i_k}=\mathsf R_{i_1j_1}\cdots\mathsf R_{i_kj_k}\,T_{j_1\ldots j_k},\qquad
T_{j_1\ldots j_k}=M_{\mathbf n(j_1\ldots j_k)} ,
```

where $`\mathbf n(j_1\ldots j_k)`$ counts the occurrences of $`x`$, $`y`$ and $`z`$ among the indices. To place a set
on another structure of the same molecule (e.g. a solute in a simulation snapshot), the rotation and
translation are obtained by the Kabsch least-squares fit of the two structures [10](References.md#ref-10) (`DMTP.superimposed`).

Expansion points can be changed with the shift-of-origin theorem,

```math
M'_{\mathbf n}(\mathbf O')=\sum_{\mathbf m\le\mathbf n}\binom{\mathbf n}{\mathbf m}
(\mathbf O-\mathbf O')^{\mathbf n-\mathbf m}M_{\mathbf m}(\mathbf O),
```

which is exact up to the highest rank kept (`DMTP.recentered`); summing the shifted moments of all sites
about one point gives the molecular moments (`DMTP.molecular_moments`).

## Traceless moments and the coulomb file format

Files in the format of [Coulomb.py (clmb)](https://github.com/globulion/clmb) and
[LIBBBG](https://github.com/globulion/libbbg) may contain moments in the traceless form of Buckingham [11](References.md#ref-11),

```math
\Theta_{ij}=\tfrac32Q_{ij}-\tfrac12\delta_{ij}Q_{kk},\qquad
\Omega_{ijk}=\tfrac52O_{ijk}-\tfrac12(\delta_{ij}O_{kll}+\delta_{ik}O_{jll}+\delta_{jk}O_{ill}),
```

and the analogous hexadecapole $`\Phi=\tfrac{35}{8}H-\ldots`$. Since $`\tfrac23\Theta`$, $`\tfrac25\Omega`$ and
$`\tfrac{8}{35}\Phi`$ are the traceless parts of the primitive moments, and the trace parts do not contribute
to the potential outside the charge distribution, `read_clmb` converts them to these equivalent primitive
moments. Any distributed property stored in this format (CAMM, ChelpG, or solvatochromic parameter sets such
as SolCAMM, SolCHELPG and SolMMM) is read into the same object and can be placed and coupled with the
multipoles of an environment; the units of the result are those of the parameters. The solvatochromic
models themselves (SolCAMM, SolMMM, SolEFP and related) and the vibrational frequency shifts computed from them
are implemented in [Solvshift (slv)](https://github.com/globulion/slv).

## Relativistic densities

`camm_spinor` applies (A) to two-component (spin–orbit) X2C densities in the spinor basis: the Hermitian
part $`(DO+OD)/2`$ of the product of the spinor density matrix and the moment operator is partitioned between
the atoms in the Mulliken way, so that the moments are real and sum to the molecular moments. Strictly, property operators for X2C densities should be transformed like the Hamiltonian
(picture change) [15](References.md#ref-15); `camm_picture_change` and `potential_picture_change` do this for sfX2C. For I, At, Pt
and Au the corrections to the charges, dipoles and traceless quadrupoles are below $`10^{-5}`$ a.u. and those
to the potential outside the molecule below $`10^{-3}`$ kcal mol⁻¹ e⁻¹, so the plain CAMM are
normally sufficient. The isotropic (trace) parts of the second and fourth moments change slightly more, but
they do not contribute to the potential outside the molecule.
