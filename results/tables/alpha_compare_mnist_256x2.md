# Alpha optimisation on `mnist_256x2` (300 sampled subdomains)

Share of subdomains where the bound is closable (>= 1e-9 or relaxation infeasible), and the mean
bound over subdomains where every column is finite.

| bound | closable | mean (finite rows) |
|---|---|---|
| alpha frozen, beta exact (fixed-alpha LP) | 93/300 (0.310) | -0.4881 |
| Adam on beta only, 20 its (lr 0.1) | 36/300 (0.120) | -0.5048 |
| Adam on all alpha + beta, 20 its (abcrown mnist_fc: lr_a 0.01, lr_b 0.03) | 19/300 (0.063) | -0.5054 |
| Adam on all alpha + beta, 20 its (NeuralSAT: lr 0.1 / 0.1) | 41/300 (0.137) | -0.4869 |
| Adam on top alpha + beta, 20 its (lr 0.1) | 37/300 (0.123) | -0.4921 |
| top alpha + beta, exact optimum (LP) | 95/300 (0.317) | -0.4635 |
| Adam on all alpha + beta, 500 its | 73/300 (0.243) | -0.4583 |
| alternating: top block then lower alphas, 3 rounds x 2 x 300 its | 80/300 (0.267) | -0.4580 |
| upper bound over all alpha + beta (triangle LP) | 96/300 (0.320) | -0.4575 |

Among the 206 subdomains with fixed-alpha `g* < 0`:
- Adam on beta only, 20 its (lr 0.1): 0 closable (0.000)
- Adam on all alpha + beta, 20 its (abcrown mnist_fc: lr_a 0.01, lr_b 0.03): 0 closable (0.000)
- Adam on all alpha + beta, 20 its (NeuralSAT: lr 0.1 / 0.1): 2 closable (0.010)
- Adam on top alpha + beta, 20 its (lr 0.1): 1 closable (0.005)
- top alpha + beta, exact optimum (LP): 2 closable (0.010)
- Adam on all alpha + beta, 500 its: 3 closable (0.015)
- alternating: top block then lower alphas, 3 rounds x 2 x 300 its: 3 closable (0.015)
- upper bound over all alpha + beta (triangle LP): 3 closable (0.015)

- Sanity: Adam on the top block above the exact top LP: 0 (must be 0).
- Exact top LP (structurally concave): 300/300.
