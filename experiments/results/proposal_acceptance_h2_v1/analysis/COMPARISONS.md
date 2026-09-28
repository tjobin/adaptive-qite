# Independent proposal/acceptance: comparative results

Ratios are measured only where both policies reach the same endpoint. Adaptive-only success is budget-relative coverage, not a finite ratio.

## Baselines

| Molecule | Policy | Endpoint | Successes / settings | Successful solve range |
|---|---|---|---:|---|
| h2_sto3g_r0.741_000.json | fixed | energy | 5/9 | 14 - 1106 |
| h2_sto3g_r0.741_000.json | fixed | state | 5/9 | 14 - 1106 |
| h2_sto3g_r0.741_000.json | backtracking | energy | 5/9 | 14 - 1106 |
| h2_sto3g_r0.741_000.json | backtracking | state | 5/9 | 14 - 1106 |
| h2_sto3g_r0.741_000.json | growth | energy | 9/9 | 14 - 182 |
| h2_sto3g_r0.741_000.json | growth | state | 9/9 | 14 - 182 |
| h2_sto3g_r2_001.json | fixed | energy | 4/9 | 56 - 1904 |
| h2_sto3g_r2_001.json | fixed | state | 4/9 | 56 - 2282 |
| h2_sto3g_r2_001.json | backtracking | energy | 4/9 | 56 - 1904 |
| h2_sto3g_r2_001.json | backtracking | state | 4/9 | 56 - 2282 |
| h2_sto3g_r2_001.json | growth | energy | 9/9 | 56 - 224 |
| h2_sto3g_r2_001.json | growth | state | 9/9 | 56 - 224 |
| h2_sto3g_r3_002.json | fixed | energy | 4/9 | 56 - 2114 |
| h2_sto3g_r3_002.json | fixed | state | 4/9 | 56 - 2464 |
| h2_sto3g_r3_002.json | backtracking | energy | 4/9 | 56 - 2114 |
| h2_sto3g_r3_002.json | backtracking | state | 4/9 | 56 - 2464 |
| h2_sto3g_r3_002.json | growth | energy | 9/9 | 56 - 238 |
| h2_sto3g_r3_002.json | growth | state | 9/9 | 56 - 238 |

## Same configuration across all molecules

| Proposal | Endpoint | Ratio | Configs meeting all 9 at every molecule | At least 8 |
|---|---|---:|---:|---:|
| coefficient | energy | 1.25 | 10/28 | 13/28 |
| coefficient | energy | 1.5 | 10/28 | 13/28 |
| coefficient | state | 1.25 | 10/28 | 13/28 |
| coefficient | state | 1.5 | 10/28 | 13/28 |
| fubini_study | energy | 1.25 | 6/28 | 8/28 |
| fubini_study | energy | 1.5 | 8/28 | 8/28 |
| fubini_study | state | 1.25 | 6/28 | 8/28 |
| fubini_study | state | 1.5 | 6/28 | 8/28 |

These counts use budget-relative coverage, which includes adaptive-only successes. Consult the strict measured-pair and unresolved counts in the JSON before making an overhead claim. All configurations are development data, not held-out validation.

## Identical pre-target behavior to growth-only

The following rows reproduce the growth-only pre-hit trial schedules on all 27 molecule/initial-step pairs. Their broad successful region is not evidence that the state-dependent proposal is doing useful work before target attainment.

| Proposal | Proposal target | Acceptance bound | Endpoint | Equal schedules / pairs | Unclipped state proposals |
|---|---:|---|---|---:|---:|
| coefficient | 0.01 | None | energy | 27/27 | 0 |
| coefficient | 0.01 | None | state | 27/27 | 0 |
| coefficient | 0.01 | 0.1 | energy | 27/27 | 0 |
| coefficient | 0.01 | 0.1 | state | 27/27 | 0 |
| coefficient | 0.03 | None | energy | 27/27 | 0 |
| coefficient | 0.03 | None | state | 27/27 | 0 |
| coefficient | 0.03 | 0.1 | energy | 27/27 | 0 |
| coefficient | 0.03 | 0.1 | state | 27/27 | 0 |
| coefficient | 0.1 | None | energy | 27/27 | 0 |
| coefficient | 0.1 | None | state | 27/27 | 0 |
| coefficient | 0.1 | 0.1 | energy | 27/27 | 0 |
| coefficient | 0.1 | 0.1 | state | 27/27 | 0 |
| coefficient | 0.3 | None | energy | 27/27 | 0 |
| coefficient | 0.3 | None | state | 27/27 | 0 |
| coefficient | 0.3 | 0.1 | energy | 27/27 | 0 |
| coefficient | 0.3 | 0.1 | state | 27/27 | 0 |
| coefficient | 1.0 | None | energy | 27/27 | 0 |
| coefficient | 1.0 | None | state | 27/27 | 0 |
| coefficient | 1.0 | 0.1 | energy | 27/27 | 0 |
| coefficient | 1.0 | 0.1 | state | 27/27 | 0 |
| fubini_study | 0.1 | None | energy | 27/27 | 0 |
| fubini_study | 0.1 | None | state | 27/27 | 0 |
| fubini_study | 0.1 | 0.1 | energy | 27/27 | 0 |
| fubini_study | 0.1 | 0.1 | state | 27/27 | 0 |
| fubini_study | 0.3 | None | energy | 27/27 | 0 |
| fubini_study | 0.3 | None | state | 27/27 | 0 |
| fubini_study | 0.3 | 0.1 | energy | 27/27 | 0 |
| fubini_study | 0.3 | 0.1 | state | 27/27 | 0 |
| fubini_study | 1.0 | None | energy | 27/27 | 0 |
| fubini_study | 1.0 | None | state | 27/27 | 0 |
| fubini_study | 1.0 | 0.1 | energy | 27/27 | 0 |
| fubini_study | 1.0 | 0.1 | state | 27/27 | 0 |
