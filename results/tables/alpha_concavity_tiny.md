# Midpoint concavity of g in (alpha, beta) on `tiny`

20 random pairs per subdomain; alpha ~ U[0,1] on freed layers, beta ~ Exp * 10^U(-1,1).
A violation is `(g(a)+g(b))/2 - g((a+b)/2) > 1e-9 (1+|g(a)|+|g(b)|)`; worst is relative to the same scale.

| hidden layers | variables | subdomains | subdomains with a violation | violating pairs | worst rel. |
|---|---|---|---|---|---|
| 1 | beta | 100 | 0 | 0/2000 | 0.00e+00 |
| 1 | top_alpha+beta | 100 | 0 | 0/2000 | 0.00e+00 |
| 1 | all_alpha+beta | 100 | 0 | 0/2000 | 0.00e+00 |
| 2 | beta | 64 | 0 | 0/1280 | 0.00e+00 |
| 2 | top_alpha+beta | 64 | 0 | 0/1280 | 0.00e+00 |
| 2 | all_alpha+beta | 64 | 59 | 221/1280 | 1.75e-01 |
| 3 | beta | 62 | 0 | 0/1240 | 0.00e+00 |
| 3 | top_alpha+beta | 62 | 0 | 0/1240 | 0.00e+00 |
| 3 | all_alpha+beta | 62 | 56 | 176/1240 | 1.56e-01 |