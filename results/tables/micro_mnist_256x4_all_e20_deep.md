Source: `results/raw/micro_mnist_256x4_all_e20_deep.jsonl`

| method | stratum | n | cert. frac | median evals→cert | mean evals (censored) | median ms→cert | mean evals spent | total s | futile stops | FALSE futile | median rel. gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| adam_abcrown_mnistfc | ALL | 540 | 0.09 | 5 | 18.8 | 20.3 | 15.2 | 101.97 | 0 | 0 | - |
| adam_neuralsat_default | ALL | 540 | 0.13 | 5 | 18.5 | 13.5 | 14.9 | 26.88 | 0 | 0 | - |
| adam_neuralsat_default+single_cut | ALL | 540 | 0.13 | 5 | 18.5 | 13.9 | 14.9 | 26.55 | 0 | 0 | - |
| xlevel_d1_m10 | ALL | 540 | 0.49 | 4 | 12.1 | 7.78 | 11.6 | 62.59 | 0 | 0 | - |
| xlevel_d1_m3 | ALL | 540 | 0.49 | 4 | 12.1 | 8.96 | 11.6 | 68.20 | 0 | 0 | - |
| xlevel_d1_m3_assume | ALL | 540 | 0.49 | 4 | 12.1 | 8.51 | 2.21 | 4.59 | 274 | 0 | - |
| adam_abcrown_mnistfc | unreachable | 274 | 0.00 | - | 20 | - | 14.3 | 47.40 | 0 | 0 | - |
| adam_neuralsat_default | unreachable | 274 | 0.00 | - | 20 | - | 14.3 | 12.98 | 0 | 0 | - |
| adam_neuralsat_default+single_cut | unreachable | 274 | 0.00 | - | 20 | - | 14.3 | 13.15 | 0 | 0 | - |
| xlevel_d1_m10 | unreachable | 274 | 0.00 | - | 20 | - | 20 | 59.73 | 0 | 0 | - |
| xlevel_d1_m3 | unreachable | 274 | 0.00 | - | 20 | - | 20 | 64.25 | 0 | 0 | - |
| xlevel_d1_m3_assume | unreachable | 274 | 0.00 | - | 20 | - | 1.47 | 1.37 | 274 | 0 | - |
| adam_abcrown_mnistfc | trivial | 15 | 1.00 | 2 | 2 | 3.05 | 1 | 7.59 | 0 | 0 | - |
| adam_neuralsat_default | trivial | 15 | 1.00 | 2 | 2 | 3.78 | 1 | 0.06 | 0 | 0 | - |
| adam_neuralsat_default+single_cut | trivial | 15 | 1.00 | 2 | 2 | 3.06 | 1 | 0.06 | 0 | 0 | - |
| xlevel_d1_m10 | trivial | 15 | 1.00 | 2 | 2 | 2.59 | 1 | 0.04 | 0 | 0 | - |
| xlevel_d1_m3 | trivial | 15 | 1.00 | 2 | 2 | 2.99 | 1 | 0.06 | 0 | 0 | - |
| xlevel_d1_m3_assume | trivial | 15 | 1.00 | 2 | 2 | 4.06 | 1 | 0.08 | 0 | 0 | - |
| adam_abcrown_mnistfc | unknown | 251 | 0.14 | 7 | 18.4 | 25.7 | 16.9 | 46.98 | 0 | 0 | - |
| adam_neuralsat_default | unknown | 251 | 0.22 | 9.5 | 17.8 | 28.1 | 16.3 | 13.84 | 0 | 0 | - |
| adam_neuralsat_default+single_cut | unknown | 251 | 0.22 | 9.5 | 17.8 | 24.2 | 16.3 | 13.34 | 0 | 0 | - |
| xlevel_d1_m10 | unknown | 251 | 1.00 | 4 | 4.1 | 7.98 | 3.1 | 2.83 | 0 | 0 | - |
| xlevel_d1_m3 | unknown | 251 | 1.00 | 4 | 4.1 | 9.53 | 3.1 | 3.89 | 0 | 0 | - |
| xlevel_d1_m3_assume | unknown | 251 | 1.00 | 4 | 4.1 | 8.59 | 3.1 | 3.14 | 0 | 0 | - |
