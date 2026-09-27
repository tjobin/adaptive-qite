# Real chemistry and portable-input validation

## Environment and scope

Validated on 2026-09-27 with Ubuntu 24.04 under WSL2, Linux aarch64,
Python 3.12.3, PySCF 2.10.0, Qiskit 2.2.1, Qiskit Nature 0.7.2,
NumPy 2.3.5 and SciPy 1.18.1. PySCF was installed from its Linux wheel;
no native Windows build or synthetic chemistry fallback was used.
The exact Python-package set is in
[constraints-chemistry-py312.txt](../constraints-chemistry-py312.txt).

The portable regression suite also runs on Windows Python 3.14.7 with **no
PySCF installation**. An isolated-subprocess test rejects any attempted PySCF
import while loading a real problem and running the QITE benchmark.

The validated chemistry is closed-shell RHF, spherical STO-3G, angstrom
coordinates, no molecular symmetry reduction, Jordan-Wigner mapping, and
$(N_\alpha,N_\beta)=(1,1)$ in the active space. RHF stationarity does not imply
unrestricted-HF stability, particularly at stretched bonds; RHF is used to define
the orbitals and initial state, not as the ground-state reference.

## Reference validation

RHF must report convergence at an energy tolerance of $10^{-12}\,E_h$ and a
gradient tolerance of $10^{-6}$ in PySCF's SCF gradient convention.
CASCI's FCI solver uses a $10^{-12}$ convergence tolerance, and its eigenvector
residual must be below $10^{-9}\,E_h$. The validation gate also requires:

1. Mapped particle-sector ground energy vs PySCF CASCI total energy:
   agreement within $10^{-9}\,E_h$.
2. Mapped HF determinant energy vs RHF total energy: the same tolerance.
3. Qiskit Nature inactive-space plus nuclear offsets vs PySCF CASCI's constant:
   the same tolerance.
4. The mapped Hamiltonian reconstructed from independently reduced CASCI
   active-space integrals vs the exported Pauli Hamiltonian: elementwise
   agreement within that tolerance.

Qiskit Nature ActiveSpaceTransformer and PySCF CASCI perform separate
active-space reductions/diagonalizations. They share the underlying PySCF
integral engine and converged RHF orbitals. This checks reduction, index ordering,
mapping, sector choice and offsets; it does not validate the continuum molecule,
the basis-set approximation, or PySCF against another chemistry package.

### H2 with all two spatial orbitals active

Here CASCI is FCI in the finite STO-3G basis. All energies include nuclear repulsion.
Numbers below are rounded for display; full precision and provenance are retained
in the linked problem artifacts.

| Bond length (angstrom) | RHF energy (Eh) | CASCI/FCI energy (Eh) | Absolute mapped-reference discrepancy (Eh) |
|---|---:|---:|---:|
| [0.741](../tests/fixtures/h2_sto3g_r0.741_000.json) | -1.116706137236105 | -1.137274405529439 | 8.88e-16 |
| [2.0](../tests/fixtures/h2_sto3g_r2_001.json) | -0.783792654277353 | -0.948641112176186 | 1.11e-16 |
| [3.0](../tests/fixtures/h2_sto3g_r3_002.json) | -0.656048251145591 | -0.933631844558499 | 5.55e-16 |

The largest FCI residual was $9.17\times10^{-16}\,E_h$; the largest mapped-HF
discrepancy was $2.22\times10^{-16}\,E_h$.

### Frozen-core cross-check

The real-chemistry integration suite additionally calculates LiH at 1.595
angstrom in STO-3G, with orbital 0 frozen and spatial orbitals 1 and 2 active.
This exercises a nonzero inactive-space offset, rather than testing only H2
where that offset vanishes. All three scalar comparisons pass the same
$10^{-9}\,E_h$ threshold. This is a CASCI reference in that small active space,
not full-basis LiH FCI.

## Portable-file contract

Version 1 supports real Jordan-Wigner Hamiltonians and computational-basis
initial determinants. Each JSON envelope contains `content` and its SHA-256.
Canonical JSON uses sorted object keys, compact separators, ASCII escaping and
finite JSON numbers. Array order, including Pauli term order, is preserved.

The content retains model conventions, active and frozen indices, all energy
offsets, active-space one-/two-electron integrals, initial bitstring, ordered
Pauli coefficients, orbital coefficients/energies/occupations, convergence
settings, package versions, generation timestamp, and validation results.

Loading rejects checksum mismatches, duplicate JSON keys, unsupported versions,
units or mappings, invalid Pauli terms, inconsistent initial sectors, failed
convergence flags, mismatched offsets, integrals or reference energies, and
excessive FCI residuals. It never invokes PySCF or silently substitutes a problem.
It recomputes the mapped reference and integral-to-Pauli consistency checks.
An SHA-256 is an integrity check, not authentication of whoever generated the file.

Regeneration may change the digest because timestamps are included and
floating-point arithmetic can vary across platforms. Compare numerical invariants
within the recorded tolerances; do not expect bitwise-identical hashes across
fresh chemistry calculations. Orbital signs are fixed by making each orbital's
largest-magnitude real AO coefficient positive; degenerate orbital rotations
are not otherwise canonicalized.

## Reproduce

After installing the chemistry requirements in a Linux Python 3.12 environment:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python generate_hamiltonians.py --distances 0.741 2.0 3.0 --output out/problems
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests/chemistry -v
```

The second command runs real chemistry, including explicit failure tests for
SCF and FCI nonconvergence. Missing PySCF is an error, not a skipped integration test.

On either Windows or Linux with only the runtime requirements:

```text
python -m unittest discover -s tests -v
python main.py --problems tests/fixtures/h2_sto3g_r0.741_000.json tests/fixtures/h2_sto3g_r2_001.json tests/fixtures/h2_sto3g_r3_002.json --controllers fixed backtracking coefficient fubini_study --initial-dts 0.05 --total-time 0.5 --max-steps 40 --output out/chemistry-validation
```

This bounded smoke benchmark ran all 12 problem/controller combinations and
reached the requested time with sector leakage below $10^{-14}$. It does **not**
establish ground-state convergence: none of these short runs attained the default
1.6 mEh accuracy target. `first_target_hit` correctly remained null.
Full solver spectra can make long-run JSON logs large; this smoke test is not a
replacement for a controlled performance experiment.

A separate regression compares full-domain QITE against exact normalized
$e^{-0.2H}|\psi_0\rangle$ and verifies decreasing state error when halving the
fixed step from 0.02 to 0.01. The domain is explicitly all four qubits:
shrinking only the time step cannot remove finite-domain projection error.

Historical report/slide figures remain unchanged and unvalidated by this work.
