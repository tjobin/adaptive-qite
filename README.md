# Adaptive time-stepping for quantum imaginary-time evolution

A noiseless, dense-statevector study of time-step selection for local QITE
([Motta et al., 2020](https://doi.org/10.1038/s41567-019-0704-4)).
The research question is whether state-dependent time-step selection reduces
algorithmic work at a specified accuracy. This is not a hardware-resource,
noise-robustness, scalability, or quantum-advantage demonstration.

## Methodology

See [the corrected methodology](docs/METHODOLOGY.md) for equations, units,
solver diagnostics, stopping rules, reference sectors, and limitations.

- `fixed`: constant step, except the final time remainder; no energy backtracking.
- `backtracking`: reduce the step only after an energy increase. This isolates
  the safeguard from the coefficient-based proposal.
- `coefficient` (library default): the corrected historical coefficient-based
  proposal with energy backtracking. Coefficient magnitude is **not** angular speed.
- `fubini_study` (opt-in): use generator variance and reject trials exceeding
  a per-local-substep Fubini-Study path-length budget. This is a **new controller**,
  not a reinterpretation of the historical results or a local-error estimator.
- `step_doubling` (opt-in): compare one full sweep with two half sweeps, reject
  excessive estimated local error, and append only the two half sweeps.
  All three evaluated sweeps are counted, even when the trial is rejected.
  This is an asymptotic first-order error estimator, not a rigorous bound.
- `growth` (opt-in ablation): geometrically increase the accepted step to its
  ceiling with the same energy safeguard, but no state-dependent proposal signal.

All methods use the same corrected QITE linear system and spectral pseudoinverse.
The benchmark does not use exact reference energies to choose time steps or stop.
Small full-Hamiltonian residual means **stationarity**, not certified ground-state
preparation.
Neither motion control nor step doubling removes finite-domain projection bias.

## Installation and validation

The QITE runtime does **not** require PySCF, Linux, or WSL:

```text
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Qiskit is pinned to 2.2.1 and Qiskit Nature to 0.7.2. NumPy is constrained below
2.4 because this Qiskit Nature version's Bravyi-Kitaev mapper uses `np.in1d`.

The default tests load [real PySCF-generated H2 fixtures](tests/fixtures), validate
their checksums, integrals, reference energies and offsets, and exercise QITE
without importing PySCF. Synthetic integrals remain only in isolated mapper tests.

## Interactive single-qubit Bloch map

The dependency-free gadget in [`gadget/`](gadget/) compares exact normalized
imaginary-time evolution from $\lvert+\rangle$ under $H=Z$ with the actual
one-qubit QITE update. For a real state on the $x$-$z$ Bloch meridian, the QITE
linear system gives

$$
A_n=\langle X\rangle_nY.
$$

The gadget evaluates this state-dependent coefficient at the beginning of each
step and applies the unitary

$$
\lvert\psi_{n+1}\rangle
=e^{-i\Delta\tau A_n}\lvert\psi_n\rangle
$$

exactly. The approximation is therefore not Euler propagation of the state.
Finite-step error arises because $A_n$ matches the exact imaginary-time tangent
only to first order and is held fixed for the full step.

The rotary $\Delta\tau$ control ranges from $0.02$ to $1.50$. Small steps track
the exact trajectory accurately but require many QITE coefficient solves and
unitary blocks. Large steps use fewer blocks but overshoot the state-dependent
flow. Linearization around the ground state gives the local error multiplier
$1-2\Delta\tau$: approach is locally monotonic through $\Delta\tau=0.5$,
oscillatory for $0.5<\Delta\tau<1$, marginal at $\Delta\tau=1$, and unstable
for $\Delta\tau>1$. The gadget displays energy error, state infidelity, the
current solved coefficient, and the number of full steps up to the time limit.
It does not add a shortened endpoint step. The sphere can be dragged to rotate
it. The $Z$ eigenvalues and imaginary time are dimensionless. Open it through a
local HTTP server:

```text
python -m http.server 8000
```

Then visit `http://localhost:8000/gadget/`. The standalone evolution model can
be checked with `node gadget/evolution.test.js`.

### Chemistry generation environment (Linux/WSL)

PySCF 2.10.0 provides Linux and macOS wheels, not Windows wheels. Use a dedicated
Python 3.12 environment in WSL/Ubuntu 24.04; do not compile PySCF natively on Windows.
From the repository in a WSL terminal:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-chemistry.txt -c constraints-chemistry-py312.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests/chemistry -v
```

The chemistry requirements include the runtime plus PySCF and require a PySCF
binary wheel. The constraints record the tested Python 3.12 Linux dependency set.
Keep the environment and PySCF scratch files on the Linux filesystem, not OneDrive.
The ordinary tests and the chemistry integration suite are deliberately separate;
the latter fails if PySCF is unavailable rather than skipping real chemistry.

## Generate once, run QITE anywhere

### 1. Export validated chemistry (requires PySCF)

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python generate_hamiltonians.py --distances 0.741 2.0 3.0 --output out/problems
```

The CLI exports H2/STO-3G, two spatial orbitals, `(N_alpha, N_beta) = (1, 1)`,
Jordan-Wigner encoding, RHF initialization, angstrom distances and Hartree energies.
The generation API also supports closed-shell molecules and contiguous active
spaces above a frozen core. Open-shell generation is explicitly unsupported.

Export fails on unconverged SCF/FCI or inconsistent reference energies. PySCF CASCI
is cross-checked against Qiskit Nature active-space reduction plus mapped-sector
diagonalization, including the nuclear and inactive-space energy offsets.

### 2. Run a portable benchmark (no PySCF)

For example, using a committed fixture on either Windows or Linux:

```text
python main.py --problems tests/fixtures/h2_sto3g_r0.741_000.json --controllers fixed backtracking coefficient fubini_study --initial-dts 0.05 0.1 --output out
```

Replace the fixture with an exported JSON file, or pass multiple files after
`--problems`. The benchmark never invokes chemistry generation, guesses a
geometry, or substitutes synthetic data when a dependency or input is missing.

The default `--domain-radius 4` covers **all four qubits**. It is an index radius,
not a domain size or a physically justified correlation length. Set it explicitly
when studying smaller domains.

To compare geometric motion control with numerical error control:

```text
python main.py --problems tests/fixtures/h2_sto3g_r0.741_000.json --controllers fubini_study step_doubling --target-rotation 0.01 --step-error-tolerance 0.0001 --total-time 0.5 --output out/numerical-comparison
```

`--target-rotation` is a per-local-substep path-length budget for `fubini_study`;
`--step-error-tolerance` is a per-macrostep estimated error budget for
`step_doubling`. Both are in radians but constrain different quantities.
Neither equals an energy tolerance or a global error guarantee.
`--solver-rtol` and `--solver-atol` expose the retained-rank thresholds for
independent solver-sensitivity studies.

Each run saves a distinct JSON record; `summary.csv` collects the results.
Records identify the source problem by SHA-256 and distinguish chemistry-generation
provenance from the QITE runtime environment. They include Hamiltonian coefficients/order,
initial state, configuration, every accepted and rejected trial, solver spectra,
actual domain sizes, final state and symmetry-sector reference diagnostics.
Proposal sources, limiting constraints, endpoint adjustments and all rejection
causes are recorded so that inactive controller budgets can be detected.
Output directories are created automatically. Reusing the same output directory
and run filenames replaces those records; use a new directory for each experiment.

The portable file retains geometry, basis, active indices, orbital coefficients,
energy offsets, active-space integrals, initial determinant, ordered Pauli terms,
SCF/FCI settings, package versions and independent validation results. The loader
verifies its checksum, reconstructs the Hamiltonian from the integrals, and
recomputes the sector reference without PySCF. See
[real-chemistry validation](docs/CHEMISTRY_VALIDATION.md) for results and limitations.

Cost means attempted sweeps, linear solves, dense QITE blocks evaluated, and
energy evaluations. Accepted opaque blocks are **not native gates or physical
circuit depth**. Diagnostic reference diagonalization and prefix-state analysis
are separate classical validation work, not controller operations.

### Trajectory diagnostics

Every benchmark record includes phase-invariant state-distance and infidelity
curves against (1) exact normalized ITE and (2) exact normalized sequential
Pauli-term splitting on the accepted schedule. The split-versus-exact curve
isolates the product-formula reference discrepancy; the QITE-versus-split curve
still contains domain, solver and generator-integration approximations.
Full-domain and restricted-domain runs are separate experiments.

Curves are evaluated at **accepted macrostep times**, not matching iteration
numbers across methods. The CSV includes final and sampled-maximum errors.
Sampled maxima do not bound unsampled states; cross-run plots require care when
time grids differ. These post-run diagnostics do not steer the controller.
Ground-state energy error, population, leakage and stationarity remain separate
metrics. See [the methodology](docs/METHODOLOGY.md) for definitions and the
step-doubling derivation and counterexample.

`first_target_hit` records the work at the first accepted state meeting both the
absolute energy-error threshold (default 1.6 mEh) and the sector-leakage threshold.
It is retrospective, not a ground-state stopping oracle. Inspect fidelity,
residuals, leakage, failure statuses, and all hyperparameters before comparing runs.

### Controlled controller study

[experiments/h2_controller_grid.json](experiments/h2_controller_grid.json) freezes
the input digests, settings, targets and budgets for an exploratory comparison.
It has four settings per policy, three H2 geometries and two separate objectives:
fixed-time ITE accuracy and ground-state preparation. Unlike the legacy
energy-only first-hit diagnostic above, the study's primary preparation target
also requires ground-space population at least 0.999.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python compare_controllers.py --protocol experiments/h2_controller_grid.json --output out/controller-study
```

The same command resumes only when protocol, input digests, source hashes and
environment match. Existing conflicting results are rejected, not overwritten.
A hard evaluated-sweep budget includes rejected trials and all step-doubling
probes. A new trial is not started unless its complete cost fits the remaining
budget. Exact references are used after each run, never to select steps or stop.

Each case retains its full accepted history, trial log, solver rank/cutoff/residual
diagnostics, reference curves and outcome in compressed JSON. Only the full
Gram spectra are omitted in these compact records; this does not change
computation or work accounting. The default standalone benchmark still includes
spectra. Failures and capped cases remain in the CSV and aggregate denominator.
Unexpected exceptions abort the study explicitly and completed records remain
available for resumption.

The protocol, complete records and interpretation are described in
[CONTROLLER_COMPARISON.md](docs/CONTROLLER_COMPARISON.md). The supplementary
fixed-step ceiling control is kept separate from the primary grid.

For standalone runs, `--max-evaluated-sweeps` applies the same optional work limit.
The corresponding termination status is `work_cap`; a budget exhausted at the
requested endpoint still reports `total_time`. `max_steps` continues to limit
accepted macrosteps independently.

### Development robustness studies

[DEVELOPMENT_ROBUSTNESS.md](docs/DEVELOPMENT_ROBUSTNESS.md) defines the small
mechanism suite, matched initial-step scans, parameter interactions and seeded
joint perturbations. These are development data, not held-out confirmation.
Version-2 study protocols support explicit Pauli models as well as validated
molecular inputs, with the same coefficient-based energy normalization for
every policy. Normalized records use generic energy/error fields rather than
mislabeling spin-model energies as Hartree.

The adaptive APIs accept `growth_factor`, `shrink_factor`, `rejection_factor`,
and `energy_backtracking`. Their defaults reproduce the prior controller rules.
The last option disables only the energy safeguard, not the FS/error acceptance
test; it is intended for the documented mechanism ablations.

The existing study runner accepts the new protocols without duplicating its
work accounting or scoring. Plots and analysis are generated by
`analyze_development.py`. Frozen protocols and complete records remain separate
from the old H2 comparison. Historical H2 source hashes are checked against the
archived original source ZIP, not incorrectly compared with later code revisions.

### Independent proposal/acceptance chemistry experiment

The next chemistry factorial separates the coefficient/FS **proposal** from
the **acceptance** rule. The library default `acceptance_policy="legacy"` preserves
all previous policies. Explicit `energy` uses the energy safeguard alone;
`energy_and_fs` adds `fs_acceptance_bound`, an independent local arc budget.
`target_rotation` remains the proposal target, not the independent acceptance bound.
Fixed stepping still never backtracks.

[PROPOSAL_ACCEPTANCE.md](docs/PROPOSAL_ACCEPTANCE.md) records the frozen grid,
dual chemical-energy/state endpoints, matched fixed-step comparisons, and
primary 25%/secondary 50% overhead criteria. These runs use **physical**
inverse-Hartree steps from 1e-4 through 1, not the normalized development-time grid.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python run_proposal_acceptance.py --protocol experiments/proposal_acceptance_h2.json --output experiments/results/proposal_acceptance_h2_v1 --workers 2
```

The launcher runs/resumes all 1,593 cases and generates complete-case audit and
paired overhead analysis afterward. It uses at most two workers; each must use
single-threaded BLAS/OpenMP as above. The same output directory cannot be used
by two coordinators concurrently. Completed cases are atomic compressed records;
changing the protocol, code, environment or worker count prevents accidental
mixing on resume. `progress.json` records case completion, while the adjacent
`proposal_acceptance_h2_v1_launch.json` distinguishes running, auditing, complete,
and explicit failure.

Partial case files are not evidence for the final conclusion. The analyzer refuses
to generate a final coverage report until every prescribed case exists and passes
the work/acceptance/endpoint audits. Censored fixed-step outcomes never receive a
finite overhead ratio. Small fixed steps may not reach either target within the
common budget even when they would converge given more work.

The frozen 1,593-case study is now complete and audited. See
[the completed report](docs/PROPOSAL_ACCEPTANCE.md#completed-results) and the
[state-endpoint 25% map](experiments/results/proposal_acceptance_h2_v1/analysis/state_overhead_1.25.svg).
Both proposal policies have sampled all-nine near-competitive regions, but those
primary qualifying regions reproduce growth-only behavior before success. Blue
cells in the maps mean adaptive-only success under the budget, not measured
finite overhead; these must not be merged with the both-successful ratio claims.

## API changes

`main.py` now requires `--problems` instead of generating from `--distances`.
Use `generate_hamiltonians.py --distances ...` first.
`generate_molecular_problem` returns a validated `MolecularProblem`;
`load_molecular_problem` loads it without PySCF.
`build_hamiltonian_and_state` remains a chemistry-only convenience API, now
requiring converged closed-shell RHF. It does not run the independent CASCI check;
use the validated generation API for benchmark inputs.

`run_adaptive_qite` now returns a `QITEResult` with named `circuit`, `state`,
`history`, `trials`, `status`, and `config` fields instead of an ambiguous tuple.
`filename`, if supplied, is the complete JSON output path. The history starts
with `dt = 0`; only accepted steps advance time.

Result schema version 2 distinguishes `attempted_trials` from `attempted_sweeps`
and `accepted_steps` from `accepted_sweeps`. The distinctions matter for step
doubling. History stores the actually applied sweep intervals; rejected probes
are never included in the final circuit.

Time uses accurate summation of accepted intervals and a documented,
machine-resolution endpoint policy. A comparable final interval may be adjusted
by at most two ulps of the total time **before** it is evolved; no arbitrary
absolute-time cutoff is used. Failure to resolve time advancement returns
`time_resolution`, not convergence. The regression grid $T=0.5,h=0.05$ now
performs ten sweeps rather than eleven.

`solve_vectorized` returns coefficients **and diagnostics**.
`adaptive_qite_step` returns a standalone sweep circuit and evolved state without
mutating its input circuit.

The misleading `get_exact_fci_energy` helper has been replaced by
`get_exact_ground_energy` (unrestricted qubit minimum) and `get_sector_reference`
(explicit particle-sector minimum). The molecular benchmark uses the latter.
The old depth plotting helper is now `make_energy_vs_qite_blocks_plot`;
reference arguments in plotting helpers are named `reference_energy` or
`reference_energies` and no longer automatically label an arbitrary input "FCI".

## Historical results

The images in [figs](figs) are retained as historical artifacts, not validated
results of this corrected implementation. The former "3x more robust" claim,
physical-depth comparison, and broad entanglement/scaling conclusions are withdrawn.
They must not be reused as evidence without regenerated data and matched baselines.
The original report and slides are not edited by this methodology revision.
