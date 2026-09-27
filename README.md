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

All methods use the same corrected QITE linear system and spectral pseudoinverse.
The benchmark does not use exact reference energies to choose time steps or stop.
Small full-Hamiltonian residual means **stationarity**, not certified ground-state
preparation.

## Installation and validation

```text
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The complete molecular workflow requires PySCF in a supported environment
(use Linux/WSL or macOS, not a native Windows PySCF source build).
Qiskit is pinned to 2.2.1 and Qiskit Nature to 0.7.2. NumPy is constrained below
2.4 because this Qiskit Nature version's Bravyi-Kitaev mapper uses `np.in1d`.

Core and reference tests do not require PySCF: the molecular-driver test uses
explicit synthetic integrals, not a substitute presented as physical H2 data.
For core/reference validation on native Windows:

```text
python -m pip install "numpy>=1.26,<2.4" "scipy>=1.11,<2" qiskit==2.2.1 qiskit-nature==0.7.2 matplotlib==3.10.6
python -m unittest discover -s tests -v
```

## Reproducible molecular benchmark

```text
python main.py --controllers fixed backtracking coefficient fubini_study --initial-dts 0.05 0.1 --distances 0.741 --output out
```

For a bond-distance study, supply more `--distances`. The explicitly defined
model is H2/STO-3G, two spatial orbitals, `(N_alpha, N_beta) = (1, 1)`,
Jordan-Wigner encoding, Hartree-Fock initialization, angstrom distances, and
Hartree energies including nuclear repulsion and active-space constants.

The default `--domain-radius 4` covers **all four qubits**. It is an index radius,
not a domain size or a physically justified correlation length. Set it explicitly
when studying smaller domains.

Each run saves a distinct JSON record; `summary.csv` collects the results.
Records include Hamiltonian coefficients/order, initial state, configuration,
package versions, every accepted and rejected trial, solver spectra, actual domain
sizes, final state, and symmetry-sector reference diagnostics. Output directories
are created automatically.

Cost means attempted sweeps, linear solves, dense QITE blocks evaluated, and
energy evaluations. Accepted opaque blocks are **not native gates or physical
circuit depth**. Diagnostic reference diagonalization and prefix-state analysis
are separate classical validation work, not controller operations.

`first_target_hit` records the work at the first accepted state meeting both the
absolute energy-error threshold (default 1.6 mEh) and the sector-leakage threshold.
It is retrospective, not a ground-state stopping oracle. Inspect fidelity,
residuals, leakage, failure statuses, and all hyperparameters before comparing runs.

## API changes

`run_adaptive_qite` now returns a `QITEResult` with named `circuit`, `state`,
`history`, `trials`, `status`, and `config` fields instead of an ambiguous tuple.
`filename`, if supplied, is the complete JSON output path. The history starts
with `dt = 0`; only accepted steps advance time.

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
