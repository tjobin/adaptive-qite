# Independent proposal/acceptance chemistry factorial

## Status and motivation

This is a **new development experiment**, not a held-out confirmation.
Earlier coefficient/FS comparisons changed both the proposal signal and the
acceptance rule. This experiment separates those changes and tests the proposed
near-competitive-preparation claim without assuming it will succeed.
The original H2 and spin-development records remain unchanged.

The protocol is [proposal_acceptance_h2.json](../experiments/proposal_acceptance_h2.json).
Its manifest, written before the first main case, captures the exact protocol,
input digests, code hashes, environment and worker count. The primary criterion
is 25% allowed work overhead; 50% is a secondary reanalysis of the **same**
observations. Neither accuracy thresholds nor work budgets change between those
two analyses.

**Execution complete:** all 1,593 cases ran and passed the full-case audit.
The run started at 2026-09-28 02:54:32 UTC and completed at 08:43:33 UTC
(approximately 5 h 49 min), with two single-threaded WSL workers. These timings
describe this execution, not a controller cost comparison. The frozen protocol
hash is `b480a7cae0bbf5d28608e569702a67e4559b9351744b26772a9bfae8f9bd8e32`.

## Factorial and baselines

Use the three validated H2/STO-3G problems at 0.741, 2.0 and 3.0 angstrom.
The Hamiltonians include nuclear repulsion and use the unchanged stored Pauli
order, RHF determinant, complete four-qubit domains and
$(N_\alpha,N_\beta)=(1,1)$ reference sector.

Evolution uses the **unscaled physical Hamiltonian**, with energy in $E_h$ and
imaginary time in $E_h^{-1}$. This differs deliberately from the normalized
development grid; no initial step is silently reinterpreted as $\Delta s$.

| Quantity | Frozen values |
|---|---|
| Initial physical step | $10^{-4+k/2}\,E_h^{-1}$, $k=0,\ldots,8$ |
| Proposal signal | Maximum coefficient; local FS speed |
| Proposal target | 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1 |
| Acceptance | Energy only, or energy plus FS arc budget |
| Independent FS acceptance budget | 0.01, 0.03, 0.1 rad when enabled |
| Baselines | Fixed, energy-backtracking only, growth-only plus energy backtracking |

This gives $3\times9\times2\times7\times4=1512$ adaptive cases and
$3\times9\times3=81$ baseline cases: **1,593 cases total**.
Each molecule/configuration row retains the same target and acceptance setting
across all nine initial steps. No favorable target may be picked separately
for each initial step when reporting a robust parameter region.

For the adaptive proposals,

$$
h_{\mathrm{raw}}=\theta_{\mathrm{prop}}/c
\quad\text{or}\quad
h_{\mathrm{raw}}=\theta_{\mathrm{prop}}/v.
$$

For independent geometric acceptance, test

$$
h\max_m v_m\leq\theta_{\mathrm{acc}}(1+10^{-12}).
$$

The same $\theta_{\mathrm{acc}}$ applies to either proposal signal and is never
derived from $\theta_{\mathrm{prop}}$. Coefficient proposal targets are
dimensionless exponent scales, not physical angular budgets. Equal numerical
proposal targets do not imply equal physical conservatism.

`acceptance_policy="legacy"` remains the library default and reproduces earlier
behavior. The factorial explicitly chooses `energy` or `energy_and_fs`.
FS-with-energy-only is a speed-based proposal without a mandatory arc guard;
coefficient-with-FS-acceptance uses a coefficient proposal followed by the same
geometric guard. The first attempted step is the supplied initial step in all
four combinations. Fixed baselines accept energy increases and never adapt.

## Common numerical and work limits

- Physical horizon $T=8\,E_h^{-1}$.
- At most 240 evaluated sweeps and 240 accepted macrosteps per case.
- Four-qubit full domain, 14 nonidentity terms per sweep: at most 3,360 local
  solves, each with the same 256-dimensional Pauli basis.
- Minimum step $10^{-8}\,E_h^{-1}$; maximum step $1\,E_h^{-1}$.
- Growth factor 2, shrink floor 0.5, rejection factor 0.5.
- Adaptive energy-increase tolerance $10^{-10}\,E_h$.
- Pseudoinverse cutoffs $10^{-10}$ relative and $10^{-12}$ absolute.
- `residual_tolerance = 0`: no finite stationarity threshold is used.

The common ceiling includes the largest fixed step, avoiding the previous
fixed-grid/adaptive-ceiling mismatch. The same maximum work applies to every
policy. Rejections, unsuccessful cases and pre-success probe work are retained.

This cap cannot resolve the ultimate cost of very small fixed steps:
$T=8$ would require 80,000 sweeps at $h=10^{-4}$. Such a run may exhaust the
budget before either accuracy target, which is a **censored observation**,
not proof of nonconvergence or an infinite measured speedup.
First-hit scoring is retrospective and uses no ground-state stopping oracle.

## Both accuracy endpoints are retained

1. **Energy endpoint:**
   $|E-E_0|\leq1.6\times10^{-3}\,E_h$ and sector leakage at most $10^{-8}$.
2. **State endpoint:** the energy endpoint plus ground-space population at
   least 0.999.

Each endpoint records its own first accepted hit, cumulative local solves,
evaluated sweeps/blocks, energy evaluations, final pass/fail, and whether every
subsequently sampled accepted state still passes.
Energy accuracy is not relabeled as high-fidelity state preparation.

Trajectory error, local motion, active proposal constraints and rejection causes
are diagnostics, not substitutes for either endpoint. Their values do not alter
the controller. All exact references stay within the fixed basis/active-space
model, not the continuum molecule.

## Paired overhead and coverage

Pair each adaptive case with **fixed stepping at the same molecule and initial
physical step**, not a retrospectively optimized fixed setting. For an endpoint
reached by both methods,

$$
R=C_{\mathrm{adaptive}}/C_{\mathrm{fixed}},
$$

where $C$ is evaluated local solves through the first accepted hit.

| Outcome | Reporting |
|---|---|
| Both hit and $R\leq1.25$ (primary) or $R\leq1.5$ (secondary) | Paired within overhead |
| Both hit above that threshold | Paired overhead exceeded |
| Adaptive only hits | Coverage advantage within the budget; no finite ratio |
| Fixed only hits | Adaptive failure |
| Neither hits | Unresolved; never qualifying |

Two counts are deliberately separate:

- **Strict ratio coverage:** only both-successful pairs within the overhead
  threshold. Report the worst measured paired ratio beside it.
- **Budget-relative supported coverage:** strict ratio cases plus adaptive-only
  successes. These latter cases support coverage under a budget, **not** a
  numerical claim that their overhead is bounded by 25% or 50%.

For every molecule, proposal, proposal target and independent acceptance setting,
report all five categories across the nine initial steps. Flag configurations
with 9/9 or at least 8/9 budget-relative supported coverage, and report their
strict-ratio coverage separately. Keep all paired ratios, targets and bounds
visible. Never combine molecules so as to conceal a consistently failing geometry.
Never infer continuous-interval guarantees between sampled grid points.

An apparent large hyperparameter region may reflect growth/shrink limits,
ceilings or backtracking overriding the proposal. Pre-hit unclipped state-based
proposal counts and rejection counters are included to diagnose that mechanism.
These counters explain activity, not causality by themselves.

## Runtime pilot and execution

The separate [pilot](../experiments/proposal_acceptance_pilot/summary.json)
times six representative H2-at-2-angstrom workloads capped at 24 sweeps.
It is not part of the main grid or a basis for choosing favorable accuracy
targets. It measured approximately 0.13-0.15 seconds per evaluated sweep on the
WSL Linux aarch64 environment with one BLAS/OpenMP thread.

At two workers, extrapolating the median and slowest pilot rates to all cases
using the full 240-sweep cap gives about **7.2-8.2 hours**. This is a planning
estimate; contention, case variation, I/O, sleep/reboots, or WSL interruptions
may change it. It is not algorithmic performance evidence.

The master permits at most two single-threaded worker processes. Main-case
records are atomically written and compressed. Numerical failures/caps are
retained, while unexpected exceptions fail the launch explicitly; they are not
turned into successful records. Resumption refuses changed protocol, code,
environment or worker count. Do not run two coordinators on the same directory.
The original sources for earlier development studies are archived separately,
so these new controls do not invalidate their source provenance.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python run_proposal_acceptance.py --protocol experiments/proposal_acceptance_h2.json --output experiments/results/proposal_acceptance_h2_v1 --workers 2
```

The adjacent `proposal_acceptance_h2_v1_launch.json` records running/auditing/
complete/failed state. `progress.json` inside the result folder reports how many
cases are complete. It is not a scientific success tally. On full completion:

- the runner creates per-case CSV and aggregate summaries;
- the analyzer verifies all 1,593 records, input/source identity, settings, work
  counts, accepted budgets, and both endpoint scores;
- `analysis/paired_overheads.json` records every pairing and both thresholds;
- `analysis/COVERAGE.md` summarizes the complete per-molecule coverage.

The analyzer refuses a partial study. No conclusion about the desired broad
near-competitive region is made before completion.

Post-completion reporting and visualization:

```text
python report_proposal_acceptance.py --output experiments/results/proposal_acceptance_h2_v1
python -m unittest discover -s tests/experiments -p test_proposal_acceptance_records.py -v
```

The additional report constructs paired proposal contrasts at fixed acceptance,
paired acceptance contrasts at fixed proposal, cross-molecule parameter regions,
and matched growth-baseline comparisons. It does not change any target, budget,
ratio threshold or classification in the frozen primary analysis.

### Secondary safeguards are a later stage

Growth factors 1.25/2/4, shrink floors 0.25/0.5/0.75, rejection factors
0.25/0.5/0.75, and ceilings 0.1/0.3/1 are **not** multiplied into this main
factorial. They require a separately labeled exploratory protocol after the
proposal/acceptance results are inspected, with only valid launch/cap pairs.
This avoids an uncontrolled all-knob search and does not silently claim that
the full high-dimensional parameter space has already been tested.

## Completed results

The [complete result directory](../experiments/results/proposal_acceptance_h2_v1)
contains all compressed case records (about 135 MB), including failures.
The frozen study ended with 643 `total_time`, 849 `work_cap`, and 101 `step_cap`
statuses. There were no omitted cases or success-shaped exception records.
Preparation success is still retrospective first hit, not synonymous with these
termination statuses.

### A sampled near-competitive region does exist

The following proposal-target sets achieve **9/9 budget-relative supported
comparisons at all three molecules**, for both declared accuracy endpoints and
the primary 25% overhead threshold:

| Proposal | Sampled targets | Acceptance choices |
|---|---|---|
| Coefficient | 0.01, 0.03, 0.1, 0.3, 1 | Energy only; energy plus 0.1-rad FS bound |
| FS speed | 0.1, 0.3, 1 | Energy only; energy plus 0.1-rad FS bound |

These are 10 of 28 coefficient configurations and 6 of 28 FS configurations.
Each configuration is held fixed across the nine initial steps **and across
the three geometries**. The statement covers only these sampled targets/initial
steps; it is not a guarantee for every intermediate real value.

Every one of these configurations reaches the relevant endpoint on all 27
molecule/initial-step combinations. Of those pairs:

- **13** have measured successful fixed baselines; the adaptive cost ratio is
  at most 1, not merely 1.25, for these qualifying configurations.
- **14** have no fixed-baseline hit within 240 sweeps. They demonstrate an
  adaptive coverage advantage at this budget, **not a measured finite speedup
  or a verified 25% overhead ratio**.

Consequently it would be incorrect to state that the ratio is measured over all
nine initial steps at each geometry. The data support both measured
near-competitiveness where the comparator succeeds and better budget coverage
where it does not.

The fixed baseline succeeds for $h_0=0.01,0.0316228,0.1,0.316228,1$ at equilibrium
and $h_0=0.0316228,0.1,0.316228,1$ at the stretched geometries. The remaining
small-step choices are censored, not intrinsically divergent. In particular,
fixed step 1 succeeds quickly at every geometry: this interval has not exposed
an upper fixed-step instability that adaptation uniquely repairs.

### Primary versus secondary overhead threshold

Number of configurations qualifying at every molecule:

| Proposal | Endpoint | All nine at 25% | All nine at 50% | At least eight at 25% | At least eight at 50% |
|---|---|---:|---:|---:|---:|
| Coefficient | Energy | 10/28 | 10/28 | 13/28 | 13/28 |
| Coefficient | State | 10/28 | 10/28 | 13/28 | 13/28 |
| FS | Energy | 6/28 | 8/28 | 8/28 | 8/28 |
| FS | State | 6/28 | 6/28 | 8/28 | 8/28 |

Relaxing the ratio only adds FS proposal target 0.03 with energy-only acceptance
or the 0.1-rad bound to the **energy** endpoint's all-nine region. At initial
step 1 on both stretched geometries this setting costs 1.5 times the fixed
baseline for the energy endpoint but 1.75 times for the state endpoint. It
therefore cannot be counted as a 50%-overhead state-preparation result.
The primary conclusion about the already-qualifying region is not dependent on
switching to the more permissive threshold.

The machine-readable [paired overhead analysis](../experiments/results/proposal_acceptance_h2_v1/analysis/paired_overheads.json)
and [per-pair CSV](../experiments/results/proposal_acceptance_h2_v1/analysis/paired_cases.csv)
retain every qualifying and nonqualifying combination. The category maps
separate censored comparisons visually:

- [Energy, 25%](../experiments/results/proposal_acceptance_h2_v1/analysis/energy_overhead_1.25.svg)
- [Energy, 50%](../experiments/results/proposal_acceptance_h2_v1/analysis/energy_overhead_1.5.svg)
- [State, 25%](../experiments/results/proposal_acceptance_h2_v1/analysis/state_overhead_1.25.svg)
- [State, 50%](../experiments/results/proposal_acceptance_h2_v1/analysis/state_overhead_1.5.svg)

Post hoc 10% maps, not preregistered, re-score the stored first-hit costs and
leave the frozen analysis files unchanged:

- [Energy, 10%](../experiments/results/proposal_acceptance_h2_v1/analysis/energy_overhead_1.1.svg)
- [State, 10%](../experiments/results/proposal_acceptance_h2_v1/analysis/state_overhead_1.1.svg)

No pair has a cost ratio of exactly 1.1, so $R<1.1$ and $R\le1.1$ coincide. Moving
from 1.25 to 1.1 reclassifies one both-hit pair per endpoint (energy 463 to 462
of 724, state 462 to 461 of 703). Measured ratios cluster at or below 1.1 or above
1.25, so the 25% conclusions are not threshold-sensitive in this interval.

```text
python report_proposal_acceptance.py --output experiments/results/proposal_acceptance_h2_v1 --post-hoc-ratios 1.1
```

### The broad successful region is growth-dominated

**Every all-nine configuration in the primary table above follows the same
pre-hit trial schedule as growth-only on all 27 pairs.** First-hit local-solve
counts are identical, and there are zero unclipped state-based proposals before
the corresponding endpoint. No energy or arc rejection occurs before those
first hits. The proposal target is high enough that growth/ceiling constraints,
not the coefficient/variance score, determine the applied steps.

The 0.1-rad guard gives the same first-hit costs as no arc guard for every
both-successful pair, for all seven targets and both proposals. It does not
make the favorable region a demonstration of active geometric protection.

Example at 2 angstrom, state endpoint, local solves:

| Initial step (1/Eh) | Fixed | Growth | Coefficient target 0.01, energy only | FS target 0.1, energy only |
|---:|---:|---:|---:|---:|
| 0.0001 | censored | 224 | 224 | 224 |
| 0.001 | censored | 182 | 182 | 182 |
| 0.01 | censored | 140 | 140 | 140 |
| 0.0316228 | 2282 | 112 | 112 | 112 |
| 0.1 | 700 | 84 | 84 | 84 |
| 0.316228 | 196 | 70 | 70 | 70 |
| 1 | 56 | 56 | 56 | 56 |

Thus broad initial-step robustness is genuinely observed, but the extra
state-dependent proposal signal is not responsible for the successful plateau.
The mechanism here is escape from unnecessarily small initial steps by simple
geometric growth, up to a suitable ceiling. This does not establish that the
same ceiling transfers to unfamiliar chemistry.

### What the controlled contrasts explain

The [mechanism contrasts](../experiments/results/proposal_acceptance_h2_v1/analysis/mechanism_contrasts.json)
compare proposal signals while holding acceptance fixed, and acceptance rules
while holding the proposal target/signal fixed. Equal numerical proposal targets
still represent different score scales, so these are not claims of optimal
tuning of either signal.

For the 189 energy-only pairs (three molecules, nine initial steps, seven
proposal targets), coefficient proposals are never more expensive than FS
proposals when both hit the same endpoint. Some small-target FS runs fail within
the budget while the corresponding coefficient runs succeed. This establishes
that the previously confounded arc rejection was **not the only difference**.
The FS score can also propose smaller steps at the same numerical target.

Adding a common tight arc bound changes that ordering in some cases: FS can be
cheaper than coefficient even with the same acceptance policy. Hence there is
still no universal policy ordering. For a fixed proposal, the tighter 0.01/0.03
guards never reduce first-hit work in this grid; they either leave the cost
unchanged, increase it, or cause an additional state-endpoint miss.

The energy-only target 0.03 FS policy is an example with active state-based
proposals: it reaches both endpoints in all 27 cases, but fails the all-nine
25% cost requirement because of overhead at the largest initial step on the
stretched geometries. Its energy endpoint enters the secondary 50% region;
its state endpoint does not. This is a useful observed tradeoff, not a reason
to replace the primary criterion after execution.

### A rigorous presentation statement

> On three full-domain H2/STO-3G instances, broad sampled proposal-target regions
> reached the declared preparation targets for all nine initial physical steps.
> They were no more expensive than matched fixed stepping wherever that baseline
> succeeded, and reached the targets in the remaining budget-censored cases.
> However, the broadest regions reproduced simple geometric step growth before
> success; an added benefit from the coefficient or FS signal was not established.

This is compatible with presenting the initial heuristic, the geometric
interpretation and their limitations. It does **not** support a claim of a
universal near-optimal controller, active FS-driven acceleration throughout the
region, held-out transfer, or hardware-resource advantage.
No further hyperparameter retuning or secondary safeguard experiment was
performed to improve these results.

## Final verification and artifact contract

- 124 portable tests pass on Windows and Linux.
- Five real-chemistry integration tests pass in Linux.
- Ten recorded-artifact audits pass on both platforms, including five new tests
  over the complete factorial and five historical-study audits.
- All 1,593 final records have matching protocol/case/input identities, complete
  history/trial arrays, consistent work counts, valid accepted energy/arc checks,
  and reproducible dual-endpoint scores.
- Reanalysis verifies that relaxing 1.25 to 1.5 cannot reduce coverage or alter
  successes/failures, and that state-target first hits never precede energy hits.
- The reported broad primary regions are checked against growth-only schedules,
  not inferred solely from equal final costs.

No changes were made to the historical chemistry inputs or original presentation
and report. No commits or pushes are performed by the experiment launcher.
The 135 MB compressed result archive is an intentional research artifact,
not a requirement for the fast unit tests. The full artifact tests require the
completed result files and intentionally fail rather than skip missing evidence.
