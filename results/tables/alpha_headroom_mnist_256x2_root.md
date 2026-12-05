# Alpha headroom on `mnist_256x2_root` (5840 subdomains)

Columns: class of the best bound with alpha frozen at the suite's alpha (exact fixed-alpha LP),
with alpha of the top hidden layer free, and with all alphas free (triangle LPs; upper bounds on
g over the freed alphas, any depth). pos = closable (>= 1e-9), neg = cannot reach 0, inf = relaxation
infeasible.

## split = all (n = 5840)

| fixed alpha | top alpha free | all alpha free | count | share |
|---|---|---|---|---|
| neg | neg | neg | 4168 | 0.714 |
| inf | inf | inf | 1265 | 0.217 |
| pos | pos | pos | 304 | 0.052 |
| neg | pos | pos | 44 | 0.008 |
| neg | neg | inf | 26 | 0.004 |
| pos | pos | inf | 17 | 0.003 |
| neg | neg | pos | 6 | 0.001 |
| inf | inf | fail | 5 | 0.001 |
| inf | fail | inf | 3 | 0.001 |
| fail | inf | inf | 2 | 0.000 |

- fixed-alpha `g* < 0`: 4244. Closable with top-layer alpha free: 44 (0.010); with all alpha free: 76 (0.018).
- Median gain of the LP bound on those that stay negative: top 0.0056, all 0.0089.

- LP time median 0.76s (top-free).

## split = val (n = 1978)

| fixed alpha | top alpha free | all alpha free | count | share |
|---|---|---|---|---|
| neg | neg | neg | 1422 | 0.719 |
| inf | inf | inf | 410 | 0.207 |
| pos | pos | pos | 125 | 0.063 |
| neg | pos | pos | 12 | 0.006 |
| neg | neg | inf | 6 | 0.003 |
| inf | inf | fail | 3 | 0.002 |

- fixed-alpha `g* < 0`: 1440. Closable with top-layer alpha free: 12 (0.008); with all alpha free: 18 (0.013).
- Median gain of the LP bound on those that stay negative: top 0.0056, all 0.0101.

- LP time median 0.74s (top-free).

## split = test (n = 3862)

| fixed alpha | top alpha free | all alpha free | count | share |
|---|---|---|---|---|
| neg | neg | neg | 2746 | 0.711 |
| inf | inf | inf | 855 | 0.221 |
| pos | pos | pos | 179 | 0.046 |
| neg | pos | pos | 32 | 0.008 |
| neg | neg | inf | 20 | 0.005 |
| pos | pos | inf | 17 | 0.004 |
| neg | neg | pos | 6 | 0.002 |
| inf | fail | inf | 3 | 0.001 |
| fail | inf | inf | 2 | 0.001 |
| inf | inf | fail | 2 | 0.001 |

- fixed-alpha `g* < 0`: 2804. Closable with top-layer alpha free: 32 (0.011); with all alpha free: 58 (0.021).
- Median gain of the LP bound on those that stay negative: top 0.0057, all 0.0087.

- LP time median 0.76s (top-free).
