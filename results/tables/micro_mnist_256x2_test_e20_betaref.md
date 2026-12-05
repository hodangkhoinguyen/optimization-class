Source: `results/raw/micro_mnist_256x2_test_e20_betaref.jsonl`

| method | stratum | n | cert. frac | median evals→cert | mean evals (censored) | median ms→cert | mean evals spent | total s | futile stops | FALSE futile | median rel. gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| adam_abcrown_mnistfc | ALL | 3762 | 0.08 | 2 | 18.9 | 9.13 | 17.6 | 425.37 | 0 | 0 | 0.0594 |
| adam_neuralsat_default | ALL | 3762 | 0.12 | 6 | 18.5 | 16.4 | 16 | 306.83 | 0 | 0 | 0.114 |
| xlevel_d1_m3 | ALL | 3762 | 0.31 | 5 | 15.6 | 17.6 | 4.2 | 149.95 | 2496 | 0 | 1 |
| adam_abcrown_mnistfc | reachable | 103 | 0.54 | 8.5 | 14.6 | 34.8 | 14 | 12.38 | 0 | 0 | 0.481 |
| adam_neuralsat_default | reachable | 103 | 0.81 | 7 | 10.3 | 18.8 | 9.54 | 4.41 | 0 | 0 | 0.347 |
| xlevel_d1_m3 | reachable | 103 | 0.95 | 4 | 5.55 | 14.4 | 4.6 | 3.55 | 0 | 0 | 0.225 |
| adam_abcrown_mnistfc | unbounded | 892 | 0.07 | 15 | 19.5 | 39.7 | 19.3 | 110.47 | 0 | 0 | - |
| adam_neuralsat_default | unbounded | 892 | 0.23 | 11 | 18.1 | 33.1 | 17.6 | 82.30 | 0 | 0 | - |
| xlevel_d1_m3 | unbounded | 892 | 0.99 | 6 | 6.64 | 20.9 | 5.65 | 40.29 | 0 | 0 | - |
| adam_abcrown_mnistfc | borderline | 1 | 0.00 | - | 20 | - | 20 | 0.04 | 0 | 0 | 0.401 |
| adam_neuralsat_default | borderline | 1 | 0.00 | - | 20 | - | 20 | 0.06 | 0 | 0 | 0.253 |
| xlevel_d1_m3 | borderline | 1 | 1.00 | 14 | 14 | 163 | 13 | 0.16 | 0 | 0 | 0.000655 |
| adam_abcrown_mnistfc | unreachable | 2594 | 0.00 | - | 20 | - | 18.3 | 296.26 | 0 | 0 | 0.0495 |
| adam_neuralsat_default | unreachable | 2594 | 0.00 | - | 20 | - | 16.6 | 218.87 | 0 | 0 | 0.09 |
| xlevel_d1_m3 | unreachable | 2594 | 0.00 | - | 20 | - | 3.89 | 104.96 | 2496 | 0 | 1 |
| adam_abcrown_mnistfc | trivial | 167 | 1.00 | 2 | 2 | 4.28 | 1 | 5.88 | 0 | 0 | 1 |
| adam_neuralsat_default | trivial | 167 | 1.00 | 2 | 2 | 3.59 | 1 | 0.88 | 0 | 0 | 1 |
| xlevel_d1_m3 | trivial | 167 | 1.00 | 2 | 2 | 3.39 | 1 | 0.92 | 0 | 0 | 1 |
| adam_abcrown_mnistfc | unknown | 5 | 0.20 | 20 | 20 | 120 | 19.8 | 0.35 | 0 | 0 | - |
| adam_neuralsat_default | unknown | 5 | 0.60 | 9 | 15.6 | 22.8 | 15 | 0.32 | 0 | 0 | - |
| xlevel_d1_m3 | unknown | 5 | 1.00 | 6 | 5.8 | 16.3 | 4.8 | 0.08 | 0 | 0 | - |
