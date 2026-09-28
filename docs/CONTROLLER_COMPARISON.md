# Controlled H2 controller comparison

## Question and scope

This is an exploratory noiseless, full-domain H2/STO-3G study, not a statistical
robustness estimate or scaling claim. It separates two questions:

1. How much algorithmic work is required to observe a specified ground-state
   preparation accuracy?
2. What work/accuracy tradeoff is obtained when approximating exact ITE at a
   fixed imaginary time?

The [protocol](../experiments/h2_controller_grid.json) was written before
execution. Its canonical SHA-256 is
`3fa6f12d6ac8c4c3f9da60bf52e09b15f428222a9c5ed5d66368628529919f7e`.
The study has **120 cases**: three geometries, five policies, four settings per
policy, and two separately executed tasks. No failed or capped setting is dropped.
No protocol setting is changed on resumption.

## Fixed inputs and numerical controls

The input fixtures are the previously validated H2 problems at 0.741, 2.0 and
3.0 angstrom. All policies at each geometry use exactly the same checksummed
Hamiltonian, stored Pauli order, RHF determinant and $(N_\alpha,N_\beta)=(1,1)$
reference. All 14 nonidentity terms use the complete four-qubit domain.

Common settings:

- Imaginary time in $E_h^{-1}$ and energy in $E_h$.
- Domain radius 4, spectral pseudoinverse relative cutoff $10^{-10}$ and absolute
  cutoff $10^{-12}$.
- `min_dt = 1e-6`, `max_dt = 0.5`.
- Adaptive energy-increase tolerance $10^{-10}\,E_h$.
- At most **240 evaluated sweeps**, including rejected trials and discarded
  step-doubling probes: 3,360 local solves for these fixtures.
- An additional cap of 240 accepted macrosteps.
- `residual_tolerance = 0`: no finite residual threshold is used to terminate
  these comparisons early. The controller still reports stationarity if the
  computed residual is exactly zero.
- One CPU thread for BLAS/OpenMP. CPU time is not the comparison metric.

Each complete step-doubling trial requires three evaluated sweeps and is started
only if the remaining budget covers all three. The two half sweeps are the
candidate; the full sweep is discarded. Other policies require one sweep per
trial. Every solve is a 256-dimensional full-domain solve here, making the solve
count a consistent algorithmic-work proxy. It is **not** a quantum measurement,
shot, native-gate or hardware-depth estimate.

## Parameter grid

| Policy | Initial step(s) | Additional varied parameter |
|---|---|---|
| Fixed | 0.02, 0.05, 0.1, 0.2 | None |
| Backtracking only | 0.02, 0.05, 0.1, 0.2 | None |
| Coefficient | 0.05, 0.2 | Target coefficient scale 0.002, 0.02 |
| Fubini-Study | 0.05, 0.2 | Local arc budget 0.002, 0.02 rad |
| Step doubling | 0.05, 0.2 | Local estimate tolerance $10^{-5}$, $10^{-4}$ rad |

The last three rows use the Cartesian product, giving four settings each.
The numerical targets in the last column are not physically equivalent error
budgets. They are deliberately varied controller parameters, not the common
benchmark success criteria.

This is a finite grid, not a complete optimization of any policy. In particular,
adaptive steps may reach 0.5 whereas the primary fixed grid ends at 0.2.
Any best-setting comparison must retain that limitation; a ceiling-step control
is useful before interpreting an apparent adaptive advantage.

## Accuracy definitions

### Preparation task

Run each setting until $T=8$, a numerical failure or a budget cap. A qualifying
accepted macrostep must simultaneously satisfy

$$
|E-E_0|\leq 1.6\times10^{-3}\,E_h,\qquad
1-\langle\Pi_0\rangle\leq10^{-3},\qquad
1-\langle\Pi_{\mathrm{sector}}\rangle\leq10^{-8}.
$$

The primary cost is the cumulative number of local solves at the **first
qualifying accepted macrostep**, including all earlier rejected/probe work.
Ground population is unconditioned: no symmetry postselection is performed.
The energy-only threshold plus leakage check is retained as a secondary outcome,
not substituted when the primary target fails.

Exact references are evaluated retrospectively. They do not choose steps,
accept trials or stop the run. A case that reaches the target and later hits the
work cap remains a first-hit success; final success and whether all subsequently
sampled states remain successful are reported separately. This does not certify
behavior between samples. For step doubling only macrostep endpoints are scored,
not the interior half step; this convention can overestimate its earliest-hit
cost relative to scoring every applied sweep.

### Trajectory task

Separate runs evolve to $T=0.5$. Success requires reaching that horizon and

$$
d_{\mathrm{FS}}\bigl(\widetilde\psi(T),\psi_{\mathrm{ITE}}(T)\bigr)
\leq10^{-3}\ \mathrm{rad}.
$$

Cost is total local solves through the fixed endpoint. An earlier capped state
is not assigned a fixed-time trajectory result. Exact ITE, exact sequential
splitting and their pairwise discrepancies remain available at every accepted
macrostep in the records. Comparing final trajectory errors does not compare
ground-state accuracy, and vice versa.

## Fixed-time trajectory results

All 60 trajectory cases reached $T=0.5$. Each entry below gives
**successful settings / 4; minimum successful local-solve count**.
The minimum is selected after observing this same grid: it is hindsight tuning,
not a held-out performance estimate.

| Policy | 0.741 angstrom | 2.0 angstrom | 3.0 angstrom |
|---|---:|---:|---:|
| Fixed | 2/4; 140 | 2/4; 140 | 2/4; 140 |
| Backtracking only | 2/4; 140 | 2/4; 140 | 2/4; 140 |
| Coefficient | 0/4; none | 0/4; none | 0/4; none |
| Fubini-Study | 2/4; 182 | 2/4; 252 | 2/4; 280 |
| Step doubling | 4/4; 378 | 4/4; 336 | 4/4; 336 |

For this target and grid, fixed step 0.05 is the cheapest successful choice at
every geometry. Step doubling has the broadest tested setting coverage, but its
extra probes increase cost. The geometric controller improves fidelity relative
to the tested coefficient heuristic; that does not make it cheaper than a
suitable fixed step. Equal numbers of sampled settings do not make grid coverage
a probability of success, and there are no sampling error bars for these
deterministic noiseless calculations.

## Ground-state preparation results

The primary joint energy/population/sector target gives the following grid
coverage and minimum successful solve counts. These are first-hit costs, not
the potentially much larger total cost of continuing to $T=8$.

| Policy | 0.741 angstrom | 2.0 angstrom | 3.0 angstrom |
|---|---:|---:|---:|
| Fixed | 4/4; 56 | 3/4; 336 | 3/4; 364 |
| Backtracking only | 4/4; 56 | 3/4; 336 | 3/4; 364 |
| Coefficient | 4/4; 42 | 4/4; 126 | 4/4; 154 |
| Fubini-Study | 4/4; 56 | 2/4; 448 | 2/4; 406 |
| Step doubling | 4/4; 588 | 1/4; 3318 | 2/4; 3276 |

Across the three geometries there are 47 first-hit successes out of 60
preparation cases. Every successful case also passes at its last accepted state
and every subsequently sampled accepted state. This is not a guarantee between
samples. Sixteen preparation cases reach $T=8$; 39 terminate at the evaluated-work
cap and five at the accepted-step cap. A cap is not relabeled convergence.

The tested coefficient heuristic reaches the primary target for all 12
preparation settings and is cheaper than the best primary-grid fixed step at
each geometry. **That is not sufficient evidence for adaptive improvement**:
the separate ceiling-step control below matches or beats those costs.

The geometric controller does not improve the minimum preparation cost over
fixed stepping in this grid: it ties at equilibrium and is more expensive at
both stretched geometries. The tight 0.002-rad budget misses the preparation
target within the work limit at both stretched geometries.
Step doubling spends substantially more solves controlling local integration
error, and its tight tolerance exhausts the work budget early on stretched H2.
These are objectives/cost tradeoffs, not implementation failures or evidence
that a local-error test guarantees fast ground-state preparation.

### Why the population criterion matters

At 2.0 angstrom, fixed step 0.02 reaches its cap at $T=4.8$ with energy error
0.8923 mEh, but ground-space infidelity is about 0.001559. At 3.0 angstrom the
corresponding values are 1.5572 mEh and 0.002595. Both meet chemical energy accuracy
but fail the primary joint target.
At 2.0 angstrom, step doubling with initial step 0.2 and tolerance $10^{-4}$
ends at about $T=5.1078$ with energy error 0.5889 mEh and infidelity 0.001029:
also an energy-only success, but a primary failure.
Keeping these cases prevents quietly weakening the success definition after
seeing the results.

Long adaptive runs can spend considerable work after first reaching the target.
For example, many coefficient/geometric runs continue rejecting energy-increasing
trials near a plateau until their common work budget is exhausted. The raw logs
retain that work; the preparation comparison explicitly uses retrospective
first-hit cost. It does not imply an implementable stopping oracle with knowledge
of the exact ground state.

## Supplementary fixed-step ceiling check

During execution, after inspecting the completed trajectory half and initial
preparation cases, the difference between the primary fixed grid's maximum step
0.2 and the adaptive ceiling 0.5 was identified as a potential comparison bias.
A **separate, explicitly supplementary** [protocol](../experiments/h2_fixed_ceiling_check.json)
therefore tests fixed step 0.5 with the same inputs, accuracy targets and budgets.
It does not replace failed primary cases or retroactively change the primary
grid. This control is not an independently preregistered result.

| Geometry (angstrom) | Preparation target first hit (time) | Solves to first hit | All later sampled states pass? | Trajectory target at T=0.5 |
|---|---:|---:|---|---|
| 0.741 | 1.0 | 28 | Yes | Fail |
| 2.0 | 4.5 | 126 | Yes | Fail |
| 3.0 | 5.0 | 140 | Yes | Fail |

All three preparation runs reach $T=8$ and pass the joint preparation target
at their final state. Their final energy errors are approximately 0.0623, 0.3980
and 0.1669 mEh, respectively. The same fixed step fails the separate trajectory
target at $T=0.5$ for all three geometries.
This is a concrete example of why good preparation performance does not imply
accurate ITE integration. It also prevents attributing an advantage over smaller
fixed steps to geometric adaptation without checking large fixed steps.

The [supplementary records](../experiments/results/h2_fixed_ceiling_v1) are stored
separately. Reproduce with:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python compare_controllers.py --protocol experiments/h2_fixed_ceiling_check.json --output out/fixed-ceiling-check
```

## What this study supports

- **No demonstrated geometric-controller cost advantage on these H2 cases.**
  In the primary grid, the geometric rule improves some trajectory errors over
  the coefficient heuristic but does not beat a suitable fixed step at the stated
  accuracy targets.
- **The coefficient heuristic's apparent preparation advantage depends on the
  fixed-step comparator.** Its best first-hit costs (42, 126, 154 solves) become
  worse, equal, and worse than the supplementary fixed-0.5 costs (28, 126, 140).
  This rules out using the smaller-fixed-step comparison alone as evidence of
  geometric benefit. It does not prove adaptation cannot help other instances.
- **Step doubling trades work for numerical fidelity.** It meets the fixed-time
  target for all 12 primary trajectory settings, but is expensive at the
  preparation target because controlling the ITE trajectory is not the same
  objective as quickly finding a sufficiently good ground-state approximation.
- **Failures are target- and budget-dependent.** Some settings that fail the
  joint preparation criterion already meet chemical energy accuracy. Some first-hit
  successes subsequently exhaust the work budget while remaining accurate.
  Neither outcome should be reduced to a generic "converged/not converged" label.

The next scientifically useful test is a wider problem family and a held-out
parameter policy, with fixed steps including the permitted adaptive ceiling.
Changing angular/error budgets after this result would be a new exploratory
study, not confirmation of the original hypothesis. There is still no evidence
here of quantum advantage, hardware-resource savings, or general superiority.

## Reproduction and audit trail

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python compare_controllers.py --protocol experiments/h2_controller_grid.json --output out/controller-study
```

The [stored results](../experiments/results/h2_controller_grid_v1) contain:

- `manifest.json`: exact protocol, input digests, expected case count, source
  hashes, package versions and thread settings;
- one compressed JSON record per case: complete accepted history, all trials,
  motion/error diagnostics, solver rank/cutoff/condition/residual data and
  retrospective reference curves;
- `summary.csv`: every case, including failures, caps and both success objectives;
- `aggregate.json`: grid coverage and best/worst successful costs per group.

Only full solver eigenvalue arrays are excluded from the compressed study logs.
Their omission changes serialization, not the solver or cost accounting.
Unexpected exceptions abort rather than create success-shaped records. Resumption
rejects protocol, source or environment changes. For another machine, use a new
output directory rather than mixing numerical environments within this study.

The input fixtures are not regenerated during these comparisons. No chemistry
approximation, Hamiltonian-term order, solver cutoff or domain choice is tuned
per policy. Historical presentation/report results are not used as baselines.

Validation: 87 portable tests pass on Windows and Linux, and five Linux
real-chemistry integration tests pass. Two additional artifact-audit tests inspect
all 126 retained records for completeness, input/source/protocol identity, exact
work accounting, acceptance budgets, target scoring and aggregate consistency:

```text
python -m unittest discover -s tests/experiments -v
```

The source-identity audit refers to this recorded study revision, archived from
commit `52def37` in [the source ZIP](../experiments/sources/h2_controller_grid_v1.zip).
It does not require later solver/scoring implementations to match historical
source hashes. Old records must not be treated as output from new code.
