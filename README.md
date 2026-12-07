# Rubiks Solver v3

[![make.fun](https://make.fun/badge.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)

A Rubik's Cube solver for make.fun's **Build the best Rubik's Cube solver, 6 December 2026** bounty ($150, 50 paid places).

`main.ts` (Node 22, no dependencies) reads the 10 instances of a set from
`/input/<id>/cube.txt` — each a 54-letter facelet string in Kociemba order —
and writes one short half-turn-metric solution per instance to
`/output/<id>/solution.txt`, inside one 60-second wall budget for the set.

## Method

Kociemba two-phase search over a cubie model with coordinate move tables
and breadth-first pruning tables:

- **Phase 1** enumerates short routes to the oriented / sliced subgroup and
  pools the candidates by their phase-2 lower bound (wide pool: up to 15
  moves past the heuristic depth, 60,000 routes per depth).
- **Phase 2** is an IDA* over the slice-preserving turns with heuristic move
  ordering, an exact transposition table, and an exact suffix table for the
  last seven moves (open-addressing hash in typed arrays).
- The cube is attacked from its **inverse**, from a third move order, and
  from **four whole-cube rotations** (two face-axis turns and two
  body-diagonal turns), each under its own node budget; only a strictly
  shorter answer replaces the incumbent.

Every search is budgeted in expanded nodes, never in wall-clock time, so
two runs on the same input write identical bytes.

## Practice score

| | score (of 1,000,000) |
|---|---:|
| House baseline (two-phase 1.0.0) | 585,405 |
| Previous live entry (v2) | 687,677 |
| **This entry (v3)** | **697,605** |

Practice moves: 19, 20, 20, 20, 19, 19, 21, 18, 20, 16. Local runtime
about 23 seconds for the set, deterministic across runs.

## License

MIT. See [LICENSE](LICENSE).
