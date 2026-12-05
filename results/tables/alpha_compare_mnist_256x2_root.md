# Alpha optimisation on `mnist_256x2_root` (300 sampled subdomains)

Share of subdomains where the bound is closable (>= 1e-9 or relaxation infeasible), and the mean
bound over subdomains where every column is finite.

| bound | closable | mean (finite rows) |
|---|---|---|
| alpha frozen, beta exact (fixed-alpha LP) | 107/300 (0.357) | -0.6228 |
| Adam on beta only, 20 its (lr 0.1) | 41/300 (0.137) | -0.6366 |
| Adam on all alpha + beta, 20 its (abcrown mnist_fc: lr_a 0.01, lr_b 0.03) | 15/300 (0.050) | -0.6479 |
| Adam on all alpha + beta, 20 its (NeuralSAT: lr 0.1 / 0.1) | 47/300 (0.157) | -0.6128 |
| Adam on top alpha + beta, 20 its (lr 0.1) | 46/300 (0.153) | -0.6201 |
| top alpha + beta, exact optimum (LP) | 111/300 (0.370) | -0.5995 |
| Adam on all alpha + beta, 500 its | 91/300 (0.303) | -0.5915 |
| alternating: top block then lower alphas, 3 rounds x 2 x 300 its | 101/300 (0.337) | -0.5914 |
| upper bound over all alpha + beta (triangle LP) | 118/300 (0.393) | -0.5913 |

Among the 193 subdomains with fixed-alpha `g* < 0`:
- Adam on beta only, 20 its (lr 0.1): 0 closable (0.000)
- Adam on all alpha + beta, 20 its (abcrown mnist_fc: lr_a 0.01, lr_b 0.03): 0 closable (0.000)
- Adam on all alpha + beta, 20 its (NeuralSAT: lr 0.1 / 0.1): 6 closable (0.031)
- Adam on top alpha + beta, 20 its (lr 0.1): 4 closable (0.021)
- top alpha + beta, exact optimum (LP): 6 closable (0.031)
- Adam on all alpha + beta, 500 its: 9 closable (0.047)
- alternating: top block then lower alphas, 3 rounds x 2 x 300 its: 11 closable (0.057)
- upper bound over all alpha + beta (triangle LP): 12 closable (0.062)

- Sanity: Adam on the top block above the exact top LP: 0 (must be 0).
- Exact top LP (structurally concave): 300/300.
