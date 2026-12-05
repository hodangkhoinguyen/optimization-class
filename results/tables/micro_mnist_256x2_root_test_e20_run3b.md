Source: `results/raw/micro_mnist_256x2_root_test_e20_run3b.jsonl`

| method | stratum | n | cert. frac | median evals→cert | mean evals (censored) | median ms→cert | mean evals spent | total s | futile stops | FALSE futile | median rel. gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| adam_neuralsat_default | ALL | 3862 | 0.10 | 8 | 18.8 | 9.97 | 15.9 | 125.18 | 0 | 0 | 0.0783 |
| adam_neuralsat_default+single_cut | ALL | 3862 | 0.10 | 8 | 18.8 | 10.3 | 10.5 | 64.71 | 1910 | 0 | 0.352 |
| level_d1_m3 | ALL | 3862 | 0.27 | 5 | 16.1 | 8.52 | 3.66 | 70.21 | 2762 | 0 | 1 |
| xlevel_d1_m10 | ALL | 3862 | 0.27 | 5 | 16.1 | 6.35 | 3.27 | 38.39 | 2802 | 0 | 1 |
| xlevel_d1_m3 | ALL | 3862 | 0.27 | 5 | 16.1 | 6.4 | 3.65 | 30.97 | 2761 | 0 | 1 |
| adam_neuralsat_default | reachable | 102 | 0.77 | 8 | 11.5 | 9.97 | 10.7 | 2.27 | 0 | 0 | 0.276 |
| adam_neuralsat_default+single_cut | reachable | 102 | 0.77 | 8 | 11.5 | 10.4 | 10.7 | 1.65 | 0 | 0 | 0.276 |
| level_d1_m3 | reachable | 102 | 0.95 | 4 | 6.05 | 5.83 | 5.1 | 1.52 | 0 | 0 | 0.159 |
| xlevel_d1_m10 | reachable | 102 | 1.00 | 4 | 5.77 | 4.44 | 4.77 | 1.58 | 0 | 0 | 0.138 |
| xlevel_d1_m3 | reachable | 102 | 0.94 | 4 | 6.19 | 4.21 | 5.25 | 1.09 | 0 | 0 | 0.162 |
| adam_neuralsat_default | unbounded | 831 | 0.23 | 12 | 18.1 | 15.5 | 17.7 | 25.01 | 0 | 0 | - |
| adam_neuralsat_default+single_cut | unbounded | 831 | 0.23 | 12 | 18.1 | 16.1 | 17.7 | 24.14 | 0 | 0 | - |
| level_d1_m3 | unbounded | 831 | 0.99 | 5 | 6.26 | 10.1 | 5.27 | 11.22 | 0 | 0 | - |
| xlevel_d1_m10 | unbounded | 831 | 0.99 | 6 | 6.23 | 7.62 | 5.24 | 12.08 | 0 | 0 | - |
| xlevel_d1_m3 | unbounded | 831 | 0.99 | 6 | 6.39 | 7.78 | 5.4 | 7.89 | 0 | 0 | - |
| adam_neuralsat_default | borderline | 4 | 0.00 | - | 20 | - | 20 | 0.11 | 0 | 0 | 0.0135 |
| adam_neuralsat_default+single_cut | borderline | 4 | 0.00 | - | 20 | - | 20 | 0.11 | 0 | 0 | 0.0135 |
| level_d1_m3 | borderline | 4 | 0.00 | - | 20 | - | 20 | 0.29 | 0 | 0 | 0.00612 |
| xlevel_d1_m10 | borderline | 4 | 0.25 | 21 | 20.2 | 74.9 | 18 | 0.38 | 2 | 0 | 0.00159 |
| xlevel_d1_m3 | borderline | 4 | 0.00 | - | 20 | - | 20 | 0.15 | 0 | 0 | 0.00827 |
| adam_neuralsat_default | unreachable | 2802 | 0.00 | - | 20 | - | 16.2 | 97.59 | 0 | 0 | 0.0683 |
| adam_neuralsat_default+single_cut | unreachable | 2802 | 0.00 | - | 20 | - | 8.72 | 38.61 | 1910 | 0 | 0.331 |
| level_d1_m3 | unreachable | 2802 | 0.00 | - | 20 | - | 3.22 | 57.00 | 2762 | 0 | 1 |
| xlevel_d1_m10 | unreachable | 2802 | 0.00 | - | 20 | - | 2.71 | 24.16 | 2800 | 0 | 1 |
| xlevel_d1_m3 | unreachable | 2802 | 0.00 | - | 20 | - | 3.16 | 21.64 | 2761 | 0 | 1 |
| adam_neuralsat_default | trivial | 121 | 1.00 | 2 | 2 | 1.28 | 1 | 0.16 | 0 | 0 | 1 |
| adam_neuralsat_default+single_cut | trivial | 121 | 1.00 | 2 | 2 | 1.28 | 1 | 0.16 | 0 | 0 | 1 |
| level_d1_m3 | trivial | 121 | 1.00 | 2 | 2 | 1.31 | 1 | 0.16 | 0 | 0 | 1 |
| xlevel_d1_m10 | trivial | 121 | 1.00 | 2 | 2 | 1.19 | 1 | 0.15 | 0 | 0 | 1 |
| xlevel_d1_m3 | trivial | 121 | 1.00 | 2 | 2 | 1.23 | 1 | 0.15 | 0 | 0 | 1 |
| adam_neuralsat_default | unknown | 2 | 0.50 | 10 | 15 | 12.9 | 14.5 | 0.04 | 0 | 0 | - |
| adam_neuralsat_default+single_cut | unknown | 2 | 0.50 | 10 | 15 | 13.4 | 14.5 | 0.04 | 0 | 0 | - |
| level_d1_m3 | unknown | 2 | 1.00 | 4.5 | 4.5 | 10.1 | 3.5 | 0.02 | 0 | 0 | - |
| xlevel_d1_m10 | unknown | 2 | 1.00 | 6 | 6 | 20.4 | 5 | 0.04 | 0 | 0 | - |
| xlevel_d1_m3 | unknown | 2 | 1.00 | 6 | 6 | 19.8 | 5 | 0.04 | 0 | 0 | - |
