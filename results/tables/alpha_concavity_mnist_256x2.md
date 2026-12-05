# Midpoint concavity of g in (alpha, beta) on `mnist_256x2`

10 random pairs per subdomain; alpha ~ U[0,1] on freed layers, beta ~ Exp * 10^U(-1,1).
A violation is `(g(a)+g(b))/2 - g((a+b)/2) > 1e-9 (1+|g(a)|+|g(b)|)`; worst is relative to the same scale.

| hidden layers | variables | subdomains | subdomains with a violation | violating pairs | worst rel. |
|---|---|---|---|---|---|
| 2 | beta | 600 | 0 | 0/6000 | 0.00e+00 |
| 2 | top_alpha+beta | 600 | 0 | 0/6000 | 0.00e+00 |
| 2 | all_alpha+beta | 600 | 443 | 913/6000 | 2.28e-01 |