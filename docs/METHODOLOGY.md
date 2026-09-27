# Corrected QITE methodology

## Scope and conventions

This implementation studies time-step selection using exact classical
statevectors and reduced density matrices. Uncompiled domain unitaries are
intentional: the cost model is algorithmic work, not hardware depth. No
measurement noise, device noise, quantum advantage, or scaling benefit is claimed.

Use $\hbar=1$, energies in $E_h$, and imaginary time in $E_h^{-1}$.
Qiskit Pauli labels are ordered $q_{n-1}\cdots q_0$; $q_0$ is least significant.
Qiskit Nature orders alpha spin orbitals before beta spin orbitals.
The projective distance convention is

$$
d_{\mathrm{FS}}(\psi,\phi)=\arccos|\langle\psi|\phi\rangle|.
$$

## 1. Correct tangent and linear system

For a normalized state and Hermitian Hamiltonian,

$$
\partial_\tau|\psi\rangle=-(H-E)|\psi\rangle,\qquad E=\langle H\rangle.
$$

A local QITE substep approximates the normalized action of $e^{-\Delta\tau h}$
by $e^{-i\Delta\tau A}$, with $A=\sum_i a_iP_i$ and real coefficients.
Minimizing the first-order state-vector residual gives

$$
S_{ij}=\operatorname{Re}\langle P_iP_j\rangle,\qquad
b_i=\operatorname{Im}\langle P_i h\rangle,\qquad Sa=b.
$$

Equivalently, $b_i=-\tfrac12\operatorname{Im}\langle[h,P_i]\rangle$.
The old implementation omitted this half while using the undoubled Gram matrix.
The corrected code has the proper imaginary-time scale; old trajectories and
step counts cannot be carried over.

The normalization subtraction drops out of the imaginary right-hand side.
An identity energy shift therefore does not affect the normalized trajectory.
The full Pauli basis, including identity, is retained. This is a phase-fixed
state-vector least-squares system, not a covariance metric silently substituted
into that system.

## 2. What is adapted

The historical proposal, now named `coefficient`, uses

$$
c_k=\max_{\ell,i}|a_{\ell,i}^{(k)}|,\qquad
\Delta\tau_{\mathrm{proposal}}=\theta_{\mathrm{target}}/c_k.
$$

It uses the preceding accepted sweep, limits step changes to factors of two,
and clips to the configured minimum and maximum. It does not enforce a
current-step coefficient bound. The target is a dimensionless coefficient
exponent scale, **not an angular-velocity or state-distance bound**.

Pauli-generated tangent vectors need not be orthogonal. Coefficients also
depend on redundant representations and on the chosen solution of a singular
system. A regression test shows that adding an idle domain qubit halves the
largest coefficient for $H=X$ while leaving physical speed unchanged.

The opt-in `fubini_study` controller instead computes, at each local substep,

$$
v_\ell=\sqrt{\langle A_\ell^2\rangle-\langle A_\ell\rangle^2}.
$$

Since that substep applies a fixed generator exactly, its projective arc length is
$\Delta\tau v_\ell$. A trial sweep is rejected and halved until

$$
\Delta\tau\max_\ell v_\ell\leq\theta_{\mathrm{target}}
$$

or the minimum step is exhausted. The next proposal uses the same speed score
and factor-of-two smoothing as the coefficient controller. Both adaptive
controllers also backtrack on an energy increase.

This bounds each **local substep's path length**, not the full sweep's speed or
distance by the same threshold. For the sequential implemented path,

$$
d_{\mathrm{FS}}(\psi_{\mathrm{before}},\psi_{\mathrm{after}})
\leq\Delta\tau\sum_\ell v_\ell.
$$

Both sides and the maximum substep arc length are logged. Local motions can
cancel; individual generators need not vanish at a full-Hamiltonian eigenstate.
This controller accounts for state geometry but measures neither landscape
curvature nor local truncation error.

`fixed` never adapts or backtracks. `backtracking` halves only on energy increases
and retains the reduced step thereafter; it is not described as fixed-step QITE.
This fourth policy isolates the energy safeguard, which the original report
identified as a major source of apparent robustness.

## 3. Error and termination

Only an actual energy increase above the numerical tolerance triggers energy
backtracking. Small negative changes are accepted; they do not imply convergence.
The fixed-step baseline accepts increases so its nominal step really stays fixed.

The monitored residual is computed without subtracting nearly equal second moments:

$$
r=\|(H-E)|\psi\rangle\|=\sqrt{\operatorname{Var}(H)}.
$$

Statuses are:

- `stationary`: $r$ meets the configured tolerance. This includes excited eigenstates.
- `total_time`: the requested imaginary time was reached, including a shorter final step.
- `step_cap`: the accepted-step budget was exhausted.
- `step_underflow`: a rejected adaptive trial cannot be reduced further.

No status alone certifies the molecular ground state. Reference energies are
used only for retrospective benchmark accuracy, not to choose or accept steps.
The final remainder may be below `min_dt`; failure of that remainder is still
reported as underflow, never as convergence.

Product-formula splitting, finite-domain tangent projection, integration of the
state-dependent generators, solver truncation, and finite imaginary time are
distinct error sources. Neither energy descent nor the geometric budget controls
all of them. Step-size, domain, ordering, and solver-cutoff studies remain necessary.

## 4. Solver and domain

The solver diagonalizes the real symmetric Gram matrix and retains eigenvalues

$$
s_j>\max(\epsilon_{\mathrm{abs}},\epsilon_{\mathrm{rel}}s_{\max}).
$$

It returns the minimum-norm solution in that retained subspace. There is no hidden
ridge or catch-all solver fallback. Every local solve logs the full spectrum,
cutoff, retained rank and condition number, $\|Sa-b\|$, and the tangent residual

$$
r_{\mathrm{local}}^2
=\operatorname{Var}(h)-2a^Tb+a^TSa.
$$

Small negative squared residuals from floating-point cancellation are clamped
only within a stated roundoff tolerance; materially negative values raise errors.
The full pure four-qubit Gram matrix has rank 31 out of 256 in the regression
test. Zero modes are expected, not evidence of an exceptional solve failure.

A domain is the support of a Pauli term expanded by an integer radius in qubit
index order. This is not necessarily geometric locality, molecular proximity,
or a bounded Jordan-Wigner string length. Log actual domain sizes.
The default H2 domain includes all four qubits.

For $D$ domain qubits, the basis has $4^D$ elements; dense basis and Gram storage
scale as $16^D$, and a dense eigensolve has cubic cost in $4^D$.
The full simulator also stores $2^n$ amplitudes. These are small-system methods.

## 5. Chemistry reference and symmetry

The reference diagonalizes the mapped Hamiltonian in a simultaneous eigenspace
of mapped $N_\alpha$ and $N_\beta$. Construction checks that the Hamiltonian
conserves these populations and that the selected sector exists.
It supports the same mapper as the Hamiltonian rather than assuming qubit
Hamming weight is electron number for every encoding.

This fixes $N$ and $S_z$, not total spin $S^2$. A singlet-specific or other
symmetry-resolved claim would require an additional explicit restriction.
The energy is exact only for the chosen active-space/basis Hamiltonian, including
its nuclear-repulsion and inactive-space constants, not for the continuum molecule.

Chemistry is generated separately from QITE. Closed-shell PySCF RHF must converge
before any export. The full MO integrals are passed to Qiskit Nature with an
explicit chemist-to-physicist index conversion; no integral-order guessing is used.
ActiveSpaceTransformer and a separate PySCF CASCI calculation reduce the same
contiguous orbital window. Their total ground energies, HF determinant energies
and core/nuclear constants must agree within the stored validation tolerance.
The CASCI eigenvector residual is checked in addition to its convergence flag.
For full-space H2 this CASCI calculation is FCI in the finite STO-3G basis.

Portable problems retain independent CASCI active-space integrals in chemist
order, all constant offsets, ordered mapped Pauli terms, the initial determinant,
model and orbital conventions, settings, package versions and validation results.
The QITE loader verifies the checksum, reconstructs the Pauli Hamiltonian from
these integrals and recomputes the particle-sector reference without importing PySCF.
Checksums detect altered artifacts; they are not signatures or proof of provenance.

Individual Pauli substeps can violate symmetries conserved by their sum.
Log sector leakage $1-\langle\Pi_{\mathrm{sector}}\rangle$ and **unconditioned**
ground-space population. Do not silently project or renormalize the state.
A total-state energy below the sector reference can reflect leakage, not
better-than-exact molecular accuracy.

## 6. Benchmark contract

Every JSON run records the exact Hamiltonian/order, initial state, parameters,
versions, states, solver diagnostics, and all attempted trials. The CSV reports
accuracy, leakage, stationarity, termination status, and accepted/rejected work.
The source-problem SHA-256 is recorded independently of runtime parameters,
alongside the original chemistry provenance. All controllers therefore consume
the same exported Hamiltonian rather than regenerating it separately.

`first_target_hit` is the first accepted state simultaneously satisfying the
absolute energy-error and sector-leakage thresholds. Its cumulative work counts
include earlier rejected trials. A null value means the requested target was not
observed; small energy error alone is not scored as a success outside the sector.
Fidelity and residual remain separate diagnostics.

Count attempted sweeps, linear solves, dense exponentials (evaluated opaque
blocks), accepted blocks, and energy evaluations. Final circuit length omits
rejected work. None of these counts is a measurement/shot estimate or native-gate
depth. Dense reference diagonalization and retrospective prefix-state simulation
are validation overhead, not part of the time-step controller.

Historical figures/table are not regenerated or endorsed by this revision.
There is no supported numerical factor for a robustness or resource improvement.
Compare identical Hamiltonians, ordering, domains, solver tolerances, initial
states, and target accuracy; include fixed and backtracking-only baselines.

## References

- [Motta et al., Nature Physics 16, 205-210 (2020)](https://doi.org/10.1038/s41567-019-0704-4):
  original local QITE and its assumptions.
- [Yuan et al., Quantum 3, 191 (2019)](https://doi.org/10.22331/q-2019-10-07-191):
  variational simulation and metric conventions.
- [Gomes et al., Advanced Quantum Technologies (2021)](https://doi.org/10.1002/qute.202100114):
  adaptive variational QITE; ansatz growth is different from time-step adaptation.
