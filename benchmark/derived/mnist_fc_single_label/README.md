Single-label versions of VNN-COMP mnist_fc properties: the same input box, and only one disjunct of the output
constraint (`Y_j >= Y_t`). Stock alpha-beta-CROWN judges a whole property at once, so its PGD attack ends a
property as soon as any label is falsified. These files make it run BaB on one hard label, so that we can
measure the per-round cost of its beta/alpha optimisation (run 7, `scripts/parse_abcrown_rounds.py`).
