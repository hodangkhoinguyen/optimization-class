Source: `results/raw/micro_mnist_256x2_test_e20_alphatop.jsonl`

| method | stratum | n | cert. frac | median evals→cert | mean evals (censored) | median ms→cert | mean evals spent | total s | futile stops | FALSE futile | median rel. gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| adam_abcrown_mnistfc_joint | ALL | 3762 | 0.08 | 2 | 18.9 | 6.19 | 18.3 | 458.34 | 0 | 0 | 0.277 |
| adam_neuralsat_default | ALL | 3762 | 0.13 | 6 | 18.4 | 21.3 | 16.9 | 404.99 | 0 | 0 | 0.14 |
| adam_neuralsat_default+single_cut | ALL | 3762 | 0.13 | 6 | 18.4 | 26.9 | 12 | 338.51 | 1556 | 0 | 0.458 |
| xlevel_d1_m10 | ALL | 3762 | 0.32 | 5 | 15.4 | 26.8 | 3.53 | 214.94 | 2561 | 0 | 1 |
| xlevel_d1_m3 | ALL | 3762 | 0.31 | 5 | 15.5 | 27.5 | 4.24 | 235.11 | 2466 | 0 | 1 |
| adam_abcrown_mnistfc_joint | reachable | 132 | 0.44 | 8.5 | 15.5 | 29.4 | 15.1 | 16.48 | 0 | 0 | 0.521 |
| adam_neuralsat_default | reachable | 132 | 0.76 | 7 | 11.2 | 24.2 | 10.5 | 9.82 | 0 | 0 | 0.334 |
| adam_neuralsat_default+single_cut | reachable | 132 | 0.76 | 7 | 11.2 | 39.2 | 10.5 | 9.95 | 0 | 0 | 0.334 |
| xlevel_d1_m10 | reachable | 132 | 0.98 | 4 | 5.27 | 27.9 | 4.29 | 8.19 | 0 | 0 | 0.21 |
| xlevel_d1_m3 | reachable | 132 | 0.95 | 4 | 5.93 | 33.6 | 4.98 | 9.93 | 0 | 0 | 0.21 |
| adam_abcrown_mnistfc_joint | unbounded | 888 | 0.07 | 15 | 19.5 | 46.7 | 19.4 | 117.50 | 0 | 0 | - |
| adam_neuralsat_default | unbounded | 888 | 0.24 | 11 | 18 | 41.3 | 17.6 | 98.63 | 0 | 0 | - |
| adam_neuralsat_default+single_cut | unbounded | 888 | 0.24 | 11 | 18 | 48.3 | 17.6 | 112.37 | 0 | 0 | - |
| xlevel_d1_m10 | unbounded | 888 | 1.00 | 6 | 6.03 | 30.8 | 5.04 | 43.95 | 0 | 0 | - |
| xlevel_d1_m3 | unbounded | 888 | 0.99 | 6 | 6.57 | 31 | 5.57 | 42.32 | 0 | 0 | - |
| adam_abcrown_mnistfc_joint | borderline | 2 | 0.00 | - | 20 | - | 20 | 0.13 | 0 | 0 | 0.283 |
| adam_neuralsat_default | borderline | 2 | 0.00 | - | 20 | - | 20 | 0.97 | 0 | 0 | 0.031 |
| adam_neuralsat_default+single_cut | borderline | 2 | 0.00 | - | 20 | - | 20 | 0.14 | 0 | 0 | 0.031 |
| xlevel_d1_m10 | borderline | 2 | 0.00 | - | 20 | - | 12.5 | 0.45 | 2 | 0 | 0.0037 |
| xlevel_d1_m3 | borderline | 2 | 0.00 | - | 20 | - | 18.5 | 0.42 | 1 | 0 | 0.00973 |
| adam_abcrown_mnistfc_joint | unreachable | 2564 | 0.00 | - | 20 | - | 19.2 | 322.01 | 0 | 0 | 0.23 |
| adam_neuralsat_default | unreachable | 2564 | 0.00 | - | 20 | - | 18 | 288.25 | 0 | 0 | 0.113 |
| adam_neuralsat_default+single_cut | unreachable | 2564 | 0.00 | - | 20 | - | 10.8 | 214.01 | 1556 | 0 | 0.415 |
| xlevel_d1_m10 | unreachable | 2564 | 0.00 | - | 20 | - | 3.13 | 160.48 | 2559 | 0 | 1 |
| xlevel_d1_m3 | unreachable | 2564 | 0.00 | - | 20 | - | 3.94 | 180.13 | 2465 | 0 | 1 |
| adam_abcrown_mnistfc_joint | trivial | 167 | 1.00 | 2 | 2 | 3.54 | 1 | 0.73 | 0 | 0 | 1 |
| adam_neuralsat_default | trivial | 167 | 1.00 | 2 | 2 | 4.53 | 1 | 6.33 | 0 | 0 | 1 |
| adam_neuralsat_default+single_cut | trivial | 167 | 1.00 | 2 | 2 | 5.43 | 1 | 1.32 | 0 | 0 | 1 |
| xlevel_d1_m10 | trivial | 167 | 1.00 | 2 | 2 | 7.78 | 1 | 1.54 | 0 | 0 | 1 |
| xlevel_d1_m3 | trivial | 167 | 1.00 | 2 | 2 | 9.7 | 1 | 2.08 | 0 | 0 | 1 |
| adam_abcrown_mnistfc_joint | unknown | 9 | 0.00 | - | 20 | - | 20 | 1.49 | 0 | 0 | - |
| adam_neuralsat_default | unknown | 9 | 0.33 | 9 | 16.8 | 40.5 | 16.4 | 1.00 | 0 | 0 | - |
| adam_neuralsat_default+single_cut | unknown | 9 | 0.33 | 9 | 16.8 | 35.1 | 16.4 | 0.73 | 0 | 0 | - |
| xlevel_d1_m10 | unknown | 9 | 1.00 | 6 | 5.56 | 33.6 | 4.56 | 0.33 | 0 | 0 | - |
| xlevel_d1_m3 | unknown | 9 | 1.00 | 6 | 5.89 | 27.3 | 4.89 | 0.24 | 0 | 0 | - |
