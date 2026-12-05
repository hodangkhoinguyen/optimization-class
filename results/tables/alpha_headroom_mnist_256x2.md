# Alpha headroom on `mnist_256x2` (5658 subdomains)

Columns: class of the best bound with alpha frozen at the suite's alpha (exact fixed-alpha LP),
with alpha of the top hidden layer free, and with all alphas free (triangle LPs; upper bounds on
g over the freed alphas, any depth). pos = closable (>= 1e-9), neg = cannot reach 0, inf = relaxation
infeasible.

## split = all (n = 5658)

| fixed alpha | top alpha free | all alpha free | count | share |
|---|---|---|---|---|
| neg | neg | neg | 3791 | 0.670 |
| inf | inf | inf | 1378 | 0.244 |
| pos | pos | pos | 372 | 0.066 |
| neg | pos | pos | 40 | 0.007 |
| neg | neg | inf | 24 | 0.004 |
| pos | pos | inf | 21 | 0.004 |
| inf | fail | inf | 13 | 0.002 |
| fail | inf | inf | 11 | 0.002 |
| neg | neg | pos | 6 | 0.001 |
| inf | inf | fail | 2 | 0.000 |

- fixed-alpha `g* < 0`: 3861. Closable with top-layer alpha free: 40 (0.010); with all alpha free: 70 (0.018).
- Median gain of the LP bound on those that stay negative: top 0.0069, all 0.0111.

- LP time median 0.89s (top-free).

## split = val (n = 1896)

| fixed alpha | top alpha free | all alpha free | count | share |
|---|---|---|---|---|
| neg | neg | neg | 1243 | 0.656 |
| inf | inf | inf | 478 | 0.252 |
| pos | pos | pos | 137 | 0.072 |
| neg | pos | pos | 12 | 0.006 |
| neg | neg | inf | 9 | 0.005 |
| fail | inf | inf | 6 | 0.003 |
| pos | pos | inf | 4 | 0.002 |
| inf | fail | inf | 4 | 0.002 |
| neg | neg | pos | 3 | 0.002 |

- fixed-alpha `g* < 0`: 1267. Closable with top-layer alpha free: 12 (0.009); with all alpha free: 24 (0.019).
- Median gain of the LP bound on those that stay negative: top 0.0063, all 0.0127.

- LP time median 0.89s (top-free).

## split = test (n = 3762)

| fixed alpha | top alpha free | all alpha free | count | share |
|---|---|---|---|---|
| neg | neg | neg | 2548 | 0.677 |
| inf | inf | inf | 900 | 0.239 |
| pos | pos | pos | 235 | 0.062 |
| neg | pos | pos | 28 | 0.007 |
| pos | pos | inf | 17 | 0.005 |
| neg | neg | inf | 15 | 0.004 |
| inf | fail | inf | 9 | 0.002 |
| fail | inf | inf | 5 | 0.001 |
| neg | neg | pos | 3 | 0.001 |
| inf | inf | fail | 2 | 0.001 |

- fixed-alpha `g* < 0`: 2594. Closable with top-layer alpha free: 28 (0.011); with all alpha free: 46 (0.018).
- Median gain of the LP bound on those that stay negative: top 0.0069, all 0.0107.

- LP time median 0.89s (top-free).
