48 one-hidden-layer subdomains (inputs 10/50/100, hidden 32/64/128, 3-12 splits), exact g* by LP.
Median relative gap (g* - best g up to K) / (g* - g(0)); slope = least-squares log-log slope over K.

| method | K=10 | K=30 | K=100 | K=300 | K=1000 | slope |
|---|---|---|---|---|---|---|
| adam_neuralsat_uncapped | 6.78e-02 | 1.40e-02 | 4.78e-04 | 1.26e-05 | 1.08e-11 | -4.55 |
| polyak_d1 | 9.04e-01 | 7.58e-01 | 7.58e-01 | 6.89e-01 | 6.89e-01 | -0.05 |
| polyak_oracle_target | 1.88e-01 | 7.80e-02 | 2.99e-02 | 1.11e-02 | 3.89e-03 | -0.84 |
| smooth_agd_theory | 5.89e-02 | 1.37e-02 | 1.73e-03 | 3.92e-04 | 1.04e-04 | -1.41 |
| smooth_gd_same_mu | 1.80e-01 | 1.82e-01 | 1.77e-01 | 1.77e-01 | 1.77e-01 | -0.01 |
| subgrad_oracle_c | 1.91e-02 | 5.77e-03 | 5.85e-04 | 1.64e-04 | 8.68e-05 | -1.25 |

T3 explicit bound g* - g(x_K) <= 2 sqrt(2 max(x_r) D) ||P|| R/(K+1): 0 violations out of 240 (problem, K) pairs; median gap/bound = 0.0261
