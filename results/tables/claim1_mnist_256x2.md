Suite `mnist_256x2`: 143 concave subdomains with finite g* > 0 (beta_hat = LP dual, Delta = g(beta_hat) - tau).
Polyak with absolute target tau + frac*Delta, cap 3000 evaluations.

| frac = delta/Delta | hit within cap | median evals to hit | theorem applies | bound violations | median hit/bound |
|---|---|---|---|---|---|
| 0.1 | 142/143 | 36.5 | yes | 0 | 0.0188 |
| 0.5 | 143/143 | 20 | yes | 0 | 0.036 |
| 1.0 | 143/143 | 13 | yes | 0 | 0.0329 |
| 1.5 | 143/143 | 12 | yes | 0 | 0.0186 |
| 1.9 | 143/143 | 11 | yes | 0 | 0.00436 |
| 2.0 | 143/143 | 10 | no | 0 | - |
| 2.5 | 143/143 | 9 | no | 0 | - |
| 4.0 | 143/143 | 7 | no | 0 | - |
