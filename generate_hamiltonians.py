"""Generate and validate portable H2/STO-3G problems. Requires PySCF."""

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from state_and_hamiltonian import generate_molecular_problem


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distances", nargs="+", type=float, default=[0.741, 2.0, 3.0])
    parser.add_argument("--output", type=Path, default=Path("out") / "problems")
    parser.add_argument("--scf-tolerance", type=float, default=1e-12)
    parser.add_argument("--scf-max-cycles", type=int, default=100)
    parser.add_argument("--fci-tolerance", type=float, default=1e-12)
    parser.add_argument("--energy-tolerance", type=float, default=1e-9)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive.")
    if any(not np.isfinite(r) or r <= 0 for r in args.distances):
        parser.error("--distances must be positive finite values in angstroms.")
    from pyscf import lib

    lib.num_threads(args.threads)
    for index, distance in enumerate(args.distances):
        problem = generate_molecular_problem(
            f"H 0 0 0; H 0 0 {distance}", scf_tolerance=args.scf_tolerance,
            scf_max_cycles=args.scf_max_cycles, fci_tolerance=args.fci_tolerance,
            energy_tolerance=args.energy_tolerance,
        )
        name = f"h2_sto3g_r{distance:g}_{index:03d}.json"
        problem.save(args.output / name)
        validation = problem.content["validation"]
        print(f"R={distance:g} A: CASCI={validation['casci_total_energy_Eh']:.12f} Eh, "
              f"mapped difference={validation['absolute_errors']['mapped_vs_casci_Eh']:.3e} Eh; "
              f"sha256={problem.digest}; {args.output / name}")


if __name__ == "__main__":
    main()
