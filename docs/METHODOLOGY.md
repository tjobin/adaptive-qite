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

### Geometry: an identity, not a heuristic

For a normalized differentiable pure state, under the distance convention above,

$$
v_{\mathrm{FS}}^2
=\langle\dot\psi|\dot\psi\rangle-|\langle\psi|\dot\psi\rangle|^2.
$$

For $\dot\psi=-iA\psi$ with Hermitian $A=\sum_i a_iP_i$,

$$
v_{\mathrm{FS}}^2=\operatorname{Var}_{\psi}(A)=a^TGa,\qquad
G_{ij}=\operatorname{Re}\langle P_iP_j\rangle
-\langle P_i\rangle\langle P_j\rangle.
$$

This covariance metric measures physical tangent length. It does **not** replace
the phase-fixed Gram matrix $S$ in the QITE solve. Computing generator moments
with the domain's reduced density matrix gives the same global pure-state speed
for a domain-supported generator. It is not a mixed-state distance calculation.

For exact normalized ITE, $\langle\psi|\dot\psi\rangle=0$, and hence

$$
v_{\mathrm{ITE}}=\sqrt{\operatorname{Var}_{\psi}(H)},\qquad
\frac{dE}{d\tau}=-2\operatorname{Var}_{\psi}(H).
$$

These are exact identities. Low variance means slow instantaneous motion/descent,
not "flat Hilbert space", small curvature, proximity to the ground state, or a
guarantee that large numerical steps are safe. Excited eigenstates also have zero
variance.

### Historical coefficient heuristic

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

### Why maximum local speed?

The preceding description is the original `acceptance_policy="legacy"` behavior.
The independent proposal/acceptance experiment now exposes:

- `acceptance_policy="energy"`: coefficient and FS proposal policies use the
  same energy-backtracking test without an FS arc rejection.
- `acceptance_policy="energy_and_fs"`: both add the same explicitly supplied
  `fs_acceptance_bound`, independent of the proposal `target_rotation`.
- `acceptance_policy="legacy"`: only the FS policy imposes an arc bound, using
  the original shared target. It remains the default for backward compatibility.

The effective bound (or null) is recorded as `effective_fs_bound`. Conflicting
or ignored bound arguments raise errors. Explicit acceptance requires energy
backtracking enabled; fixed stepping remains truly fixed and cannot be assigned
an adaptive arc guard. Step doubling retains its original acceptance policy.
The proposal score, local QITE solve, smoothing and rejection-factor rules are
unchanged. This factorial distinguishes geometric **step prediction** from
strict geometric **acceptance**, which earlier complete-policy comparisons mixed.

The maximum is a **design choice**: it budgets every individual substep rather
than the complete sweep. With $M$ substeps the sum of arc lengths can be up to
$M\theta_{\mathrm{target}}$. Using a sum would instead budget total path length;
a full-sweep displacement would permit cancellation of intermediate motion.
These are different controllers and should not be described interchangeably.
The speed of a specified state path is geometric, but the maximum over local
generators depends on the Hamiltonian decomposition and term order. Splitting
one term into smaller terms can change that score without changing $H$.

The angular target (default 0.05 rad in the benchmark), factor-of-two proposal
limits and time-step caps are tunable heuristics, not theorem-derived error
tolerances. The preceding accepted sweep supplies a *prediction* of the next
speed. The trial recomputes all generators at its own sequential states before
acceptance, so stale predictions do not bypass the local arc test. The
implementation allows a relative $10^{-12}$ rounding slack on that test.

All proposal-based policies first limit changes to $[h/2,2h]$, then clamp to
`[min_dt,max_dt]`. Endpoint handling comes last. Energy increases above
`energy_increase_tolerance` (default $10^{-10}\,E_h$) reject every adaptive trial.
This safeguard is numerical, not a proof of trajectory accuracy. It would need
a different statistical treatment under shot noise.

`fixed` never adapts or backtracks. `backtracking` halves only on energy increases
and retains the reduced step thereafter; it is not described as fixed-step QITE.
This fourth policy isolates the energy safeguard, which the original report
identified as a major source of apparent robustness.

The development ablation `growth` requests $h_{\mathrm{raw}}=g h$ without a
state-dependent score. It uses the same proposal bounds and energy safeguard.
`growth_factor` $g>1$, `shrink_factor` $0<r<1$, and `rejection_factor` $0<b<1$
make the previously fixed factors explicit: proposal limits are $[rh,gh]$ and
rejection retries use $bh$ subject to the floor. Defaults $g=2,r=b=0.5$ preserve
the previous rules. `energy_backtracking=False` disables only the energy-increase
test for controlled ablations. Fixed stepping never uses that safeguard.
Nonadvancing rejection reductions report time-resolution failure.
All settings are recorded and validated; see the
[development protocol](DEVELOPMENT_ROBUSTNESS.md) for why their sensitivity is
tested independently rather than assumed harmless.

### Hyperparameter-free step limits

`None` removes a step-size hyperparameter; numeric defaults are unchanged and
reproduce the stored development records exactly.

- `growth_factor=None`, `shrink_factor=None`: the coefficient/FS proposal
  $\theta_{\mathrm{target}}/s_k$ is not limited relative to $h$.
- `max_dt=None`: no ceiling; the final-time remainder still applies.
- `initial_dt=None` (coefficient/FS only): the first step is
  $\theta_{\mathrm{target}}/s_0$, where $s_0$ is the score of a zero-duration
  probe solving every local generator at the initial state. The probe applies no
  gates, is charged as one evaluated sweep, counts toward `max_evaluated_sweeps`,
  and is stored as `initial_probe`.
- `rejection_factor=None`: after an FS-bound rejection retry at
  $\min\{h/2,\,h\,\theta_{\mathrm{bound}}/\ell_{\max}\}$, where $\ell_{\max}$ is the
  trial's measured maximum local arc. Other rejections bisect. The trial's
  sequential speeds depend on $h$, so the rescaled retry is a prediction, not a
  guarantee.

With all five set to `None`, coefficient/FS keep only $\theta_{\mathrm{target}}$,
`min_dt`, and the acceptance tolerances. This is an ablation. A development pilot
on the matched-initial models ($\theta\in\{0.003,\ldots,1\}$) showed that the
legacy $2h$ limit is not merely smoothing. On normalized H2 at 2 Å with
$\theta=0.03$, the coefficient score stays at $s\approx0.0078$ at a nonground
sweep fixed point: each accepted $h\approx1.92$ sweep has local path length
$0.46$ rad but net FS displacement $\sim10^{-16}$, so individual generators do not
vanish while their sweep cancels. The unlimited proposal cycles between rejected
$\approx3.84$ and accepted $\approx1.92$ steps and stalls at normalized energy error
$7.07\times10^{-3}$. The legacy cascade reached $0.12$ and the $2h$ limit held it
there, meeting the target. Neither score measures this $h$-dependent fixed-point
bias; the logged net-displacement-to-path ratio does detect the stall.

### Step-doubling baseline: numerical error, not motion

Let $\Phi_h$ denote one complete QITE sweep, recomputing each generator as usual.
The new opt-in `step_doubling` policy evaluates, from the same starting state,

$$
|\psi_c\rangle=\Phi_h(|\psi\rangle),\qquad
|\psi_f\rangle=\Phi_{h/2}(\Phi_{h/2}(|\psi\rangle)),\qquad
\delta=d_{\mathrm{FS}}(\psi_c,\psi_f).
$$

For a smooth first-order method with local error $C h^2+O(h^3)$, two half steps
have leading error $C h^2/2$. Their difference from one full step has the same
leading magnitude. Thus the usual fine-step local-error estimate is

$$
\widehat e_f=\frac{\delta}{2^p-1}=\delta,\qquad p=1.
$$

This is an **asymptotic estimate**, not an upper bound. Smoothness can fail when
the retained solver rank changes. Projection/regularization bias is not detected
merely by comparing two discretizations of the same biased evolution.

Accept only if $\widehat e_f\leq\epsilon_{\mathrm{step}}$ and the shared energy
safeguard passes. The default $\epsilon_{\mathrm{step}}=10^{-4}$ rad is an
absolute **per-macrostep** budget, distinct from the geometric angular target,
the benchmark energy target, and any global-trajectory accuracy target.
No geometric arc constraint is imposed by this baseline.

On acceptance, append **both half-sweep circuits**, discard the full-sweep
circuit, and advance time by $h$. No Richardson extrapolation or state-vector
mixing is performed. This remains a first-order method.
Propose

$$
h_{\mathrm{raw}}=0.9h
\left(\frac{\epsilon_{\mathrm{step}}}{\widehat e_f}\right)^{1/2},
$$

then apply the same growth/shrink and min/max limits as above. The exponent
$1/2$ follows the leading local-error order; the 0.9 safety factor and factor-of-two
limits are conservative heuristic choices. Zero estimated error requests maximum
permitted growth, not an unbounded actual step. Rejection halves the macrostep
and retries from the unchanged state, down to the permitted floor.

Each trial evaluates three sweeps, with no probe reuse, including rejected
trials. Only the fine candidate needs an energy evaluation. `max_steps` counts
accepted macrosteps; `min_dt` limits the macrostep, not its internal half sweeps.

A regression counterexample is a Bell state with $H=Z_0$ and a one-qubit domain.
The local mixed-state QITE update stalls; both numerical paths are identical and
$\widehat e_f=0$, while the full-H residual and exact-ITE trajectory error are
nonzero. Neither step doubling nor a small geometric budget certifies domain
adequacy or ground-state convergence.

### Constraint diagnostics

Each trial records the proposal's source, raw and limited time step, every
proposal limit that changed it, endpoint adjustments, and **all** rejection
reasons. The legacy `reason` field gives the first reason only. Constraints are
listed in application order; the last clamp that changed the proposal determines
its final capped value before endpoint handling. An empty constraint list means
the proposal rule itself was used. Equality with a bound is not counted as a
clamp. A null raw proposal denotes unbounded/overflowed proposed growth, never
an infinite applied step.

Use these records to distinguish actual geometric adaptation from runs governed
by initial steps, growth limits, `max_dt`, energy rejections or the final remainder.
Identical schedules under inactive budgets are not evidence that two controllers
have equivalent geometric behavior.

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
- `work_cap`: the next complete trial would exceed the evaluated-sweep budget.
  This optional limit includes rejected work and all three step-doubling sweeps;
  it never starts a partial trial.
- `step_underflow`: a rejected adaptive trial cannot be reduced further.
- `time_resolution`: a positive interval cannot advance the represented clock,
  or step doubling cannot represent two equal halves with the original total.
  No further trial is performed and this is not reported as successful completion.

No status alone certifies the molecular ground state. Reference energies are
used only for retrospective benchmark accuracy, not to choose or accept steps.
The final remainder may be below `min_dt`; failure of that remainder is still
reported as underflow, never as convergence.

Product-formula splitting, finite-domain tangent projection, integration of the
state-dependent generators, solver truncation, and finite imaginary time are
distinct error sources. Neither energy descent nor the geometric budget controls
all of them. Step-size, domain, ordering, and solver-cutoff studies remain necessary.

### Time boundaries and floating-point resolution

Time is recomputed with `math.fsum` from **accepted macrostep durations**, not
incremented with an accumulating rounded running sum. Rejections do not alter
this list, the accepted circuit, or the accepted state.

Before evolution, truncate a proposed interval to the remaining time if needed.
If a proposal is just below the remainder, extend that **actual evolved interval**
to the remainder only when the gap is at most

$$
\min\{2\,\operatorname{ulp}(T),h_{\mathrm{proposal}}/2\}.
$$

Here `ulp(T)` is binary64 spacing at the requested total time. The second bound
ensures a tiny proposal is not replaced by a much larger endpoint remainder.
This resolution policy removes artificial final sweeps while allowing real
remainders, including those below `min_dt`. The final interval may exceed a
nominal fixed step or `max_dt` only by this explicitly logged roundoff adjustment.
The adjusted interval is subjected to the same acceptance tests as any other
trial; there is no state-free advancement to the endpoint.

There is no absolute "small time" cutoff. $T=0$ performs no sweeps; positive small
durations are evolved. Accepted times must strictly increase. Reaching $T$ takes
precedence over stationarity and the accepted-step cap. Underflow/resolution
failure retains the last accepted time rather than pretending to have reached $T$.

Boundary tests cover binary-exact and decimal grids, 1,000-step accumulation,
genuine remainders, neighboring floating-point endpoints, tiny positive times,
rejected endpoint trials, and step-cap precedence. They check states and work
counts as well as timestamps. For example, $T=0.5,\ h=0.05$ now takes ten sweeps,
not eleven, and $T=0.53$ retains the final 0.03 interval.

### Trajectory error is not ground-state error

The benchmark evaluates the exact normalized trajectory

$$
|\psi_{\mathrm{ITE}}(\tau)\rangle=
\frac{e^{-\tau H}|\psi_0\rangle}{\|e^{-\tau H}|\psi_0\rangle\|}
$$

at each accepted macrostep time $\tau_k$. For the QITE state
$|\widetilde\psi_k\rangle$ it reports

$$
\epsilon_k=d_{\mathrm{FS}}(\psi_{\mathrm{ITE}}(\tau_k),\widetilde\psi_k),
\qquad
\eta_k=1-|\langle\psi_{\mathrm{ITE}}(\tau_k)|\widetilde\psi_k\rangle|^2
=\sin^2\epsilon_k.
$$

These compare **states at equal imaginary times**, not equal iterations.
Angles are computed from phase-aligned state-vector chords using `atan2`, not
`arccos` of a nearly unit overlap, to retain resolution near zero.
The spectral ITE reference rescales logarithmic eigenbasis amplitudes to avoid
overflow and underflow. It is a dense floating-point reference, not exact
arithmetic; very long-time results still depend on numerical eigenvectors and
initial overlaps.

The second reference applies each normalized $e^{-h h_\ell}$ exactly in the
stored Pauli order. Across accepted macrosteps it follows the actual applied
sweep intervals: one $h$ for ordinary policies, two $h/2$ intervals for step
doubling. Rejected sweeps and discarded full-step probes are excluded from this
reference trajectory.

The output separates:

| Diagnostic prefix | Interpretation |
|---|---|
| `qite_vs_exact` | Total state-trajectory discrepancy from normalized ITE |
| `split_vs_exact` | Splitting discrepancy on this accepted time schedule |
| `qite_vs_split` | QITE approximation discrepancy from the exact split trajectory |

Each has a distance in radians and an infidelity, recorded as a curve and as
final/sampled-maximum values. These errors are **not additive scalar components**.
`qite_vs_split` can include generator integration, finite-domain projection and
solver truncation errors. Full-domain and restricted-domain runs must be compared
separately while controlling ordering and solver settings.

The initial state is included. Maxima are over accepted macrostep endpoints only,
not continuous-time bounds or interior half-step maxima. Different adaptive grids
can sample different maxima. For cross-run curves use common observation times
or state explicitly which grids are compared; the benchmark does not interpolate
quantum states or rerun a controller to manufacture common samples.

Energy error, ground-space population, sector leakage and the full-H residual
remain separate ground-state diagnostics. Exact ITE has zero trajectory error but
generally nonzero ground-state error at finite time. A useful ground-state
preparation heuristic need not be the most faithful ITE integrator.
All exact-reference calculations are post-run classical validation and do not
influence proposals, rejection, or termination.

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

Results now use `result_schema_version = 2`. `attempted_trials` counts candidate
macrosteps; `attempted_sweeps` counts actual sweep evaluations (three per
step-doubling trial, one otherwise). `accepted_steps` counts accepted macrosteps;
`accepted_sweeps` counts sweeps appended to the circuit (two per accepted
step-doubling macrostep). `energy_evaluations` is one initial evaluation plus one
fine-candidate evaluation per trial. `step_error_evaluations` counts coarse/fine
overlap comparisons; the separate endpoint-distance diagnostics are not hardware
measurement estimates.

Every trial stores `evaluated_sweep_dts` and `candidate_sweep_dts`. For step
doubling these are $[h,h/2,h/2]$ and $[h/2,h/2]$, respectively; for other
policies both are $[h]$. Solver records/domain sizes concatenate all evaluated
sweeps in that order, including the discarded full sweep. Motion statistics
refer to the candidate path only, not that discarded probe.
Accepted history entries contain `applied_sweep_dts`; these preserve the schedule
needed to reconstruct both the accepted circuit and the product-formula reference.
The first-target-hit report uses cumulative actual work, not trial count as a
proxy for sweep count.

`max_evaluated_sweeps` is an optional hard budget. For a common full domain and
common ordered Hamiltonian it is equivalent to a common number of local solves
(14 per sweep for the H2 fixtures). The accepted-step cap is a separate safeguard.
The core solver does not consult exact reference targets when applying either
limit. Completing the requested time takes precedence over budget termination.

`QITEResult.to_dict(include_spectra=False)` omits only Gram eigenvalue arrays
and labels the result `solver_spectra_included = false`. Rank, cutoff, retained
condition number, both local residuals, trials and all counters are unchanged.
This serialization option does not omit solver work or modify the dynamics.

Historical figures/table are not regenerated or endorsed by this revision.
There is no supported numerical factor for a robustness or resource improvement.
Compare identical Hamiltonians, ordering, domains, solver tolerances, initial
states, and target accuracy; include fixed and backtracking-only baselines.

## 7. Numerical validation of the new diagnostics

Validation on 2026-09-27 includes the boundary grid above, a smooth one-qubit
example where the coarse/fine discrepancy scales quadratically with the step,
agreement between estimated and actual fine-step local error at small step,
phase invariance and tiny-angle resolution, identity energy shifts, term-order
sensitivity, and the restricted-domain stall counterexample.
Actual applied fine circuits and all three probe costs are checked independently.

An end-to-end check uses the committed equilibrium H2 fixture, $T=0.1\,E_h^{-1}$,
initial step $0.05\,E_h^{-1}$, angular budget 0.002 rad and local-error budget
$10^{-5}$ rad. Other settings are the benchmark defaults. The following are
**validation observations**, not equal-accuracy performance comparisons:

| Domain radius | Policy | Evaluated linear solves | Final QITE/exact FS distance (rad) |
|---:|---|---:|---:|
| 4 (full system) | fixed / coefficient (same schedule here) | 28 each | 2.749084e-4 |
| 4 | fubini_study | 56 | 1.939795e-4 |
| 4 | step_doubling | 378 | 4.244196e-5 |
| 0 (Pauli support only) | fixed / coefficient (same schedule here) | 28 each | 1.356969e-3 |
| 0 | fubini_study | 56 | 1.356776e-3 |
| 0 | step_doubling | 84 | 1.356620e-3 |

The geometric rule rejects one trial in each domain setting, so the budget
actually constrains these tests rather than remaining inactive. Full-domain step
doubling rejects two trials; its largest accepted estimate is about
$7.99\times10^{-6}$ rad. Restricted-domain step doubling accepts estimates below
$2.68\times10^{-7}$ rad yet retains an approximately $1.36\times10^{-3}$ rad
trajectory error. This demonstrates why the local estimate cannot certify the
total error of restricted-domain QITE. Smaller geometric steps likewise do not
remove that projection error.

For the full-domain run, step doubling is more faithful to the ITE trajectory
but its final ground-energy error (14.921 mEh) is slightly larger than fixed
stepping (14.849 mEh). At this short time no method reaches chemical accuracy.
Ground-state preparation and trajectory simulation are different objectives.

Reproduce from either supported runtime environment; change `--domain-radius`
to 0 and use a different output directory for the restricted-domain comparison:

```text
python main.py --problems tests/fixtures/h2_sto3g_r0.741_000.json --controllers fixed coefficient fubini_study step_doubling --initial-dts 0.05 --total-time 0.1 --max-steps 100 --target-rotation 0.002 --step-error-tolerance 0.00001 --domain-radius 4 --output out/numerics-full
python -m unittest discover -s tests -v
```

Use single-threaded BLAS/OpenMP when reproducing numerical timings; timings are
not compared here. Regenerated values need only agree within numerical
tolerances. Old experiment files use earlier accounting semantics and should
not be mixed with result schema version 2 without migration.

## References

- [Motta et al., Nature Physics 16, 205-210 (2020)](https://doi.org/10.1038/s41567-019-0704-4):
  original local QITE and its assumptions.
- [Yuan et al., Quantum 3, 191 (2019)](https://doi.org/10.22331/q-2019-10-07-191):
  variational simulation and metric conventions.
- [Gomes et al., Advanced Quantum Technologies (2021)](https://doi.org/10.1002/qute.202100114):
  adaptive variational QITE; ansatz growth is different from time-step adaptation.
