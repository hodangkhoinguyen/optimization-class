Source: `results/raw/micro_mnist_256x2_root_test_e20_run2.jsonl`

| method | stratum | n | cert. frac | median evals→cert | mean evals (censored) | median ms→cert | mean evals spent | total s | futile stops | FALSE futile | median rel. gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| adam_neuralsat_default | ALL | 3862 | 0.10 | 8 | 18.8 | 11 | 15.9 | 128.18 | 0 | 0 | 0.0783 |
| adam_neuralsat_default+single_cut | ALL | 3862 | 0.10 | 8 | 18.8 | 11.6 | 10.5 | 68.81 | 1910 | 0 | 0.352 |
| bold_adam | ALL | 3862 | 0.19 | 9 | 17.9 | 10.2 | 17.7 | 87.01 | 0 | 0 | 0.0811 |
| level_d1_m10 | ALL | 3862 | 0.27 | 5 | 16 | 9.82 | 3.23 | 85.50 | 2796 | 0 | 1 |
| level_d1_m3 | ALL | 3862 | 0.27 | 5 | 16.1 | 9.53 | 3.66 | 75.14 | 2762 | 0 | 1 |
| polyak_d1_adamprec | ALL | 3862 | 0.13 | 8 | 18.5 | 9.15 | 18.4 | 92.74 | 0 | 0 | 1 |
| adam_neuralsat_default | reachable | 102 | 0.77 | 8 | 11.5 | 11 | 10.7 | 1.72 | 0 | 0 | 0.276 |
| adam_neuralsat_default+single_cut | reachable | 102 | 0.77 | 8 | 11.5 | 11.5 | 10.7 | 1.81 | 0 | 0 | 0.276 |
| bold_adam | reachable | 102 | 0.87 | 7 | 9.3 | 7.77 | 8.43 | 1.11 | 0 | 0 | 0.185 |
| level_d1_m10 | reachable | 102 | 1.00 | 4 | 5.22 | 7.48 | 4.22 | 1.77 | 0 | 0 | 0.127 |
| level_d1_m3 | reachable | 102 | 0.95 | 4 | 6.05 | 6.51 | 5.1 | 1.67 | 0 | 0 | 0.159 |
| polyak_d1_adamprec | reachable | 102 | 0.75 | 8 | 12.5 | 9.51 | 11.8 | 1.57 | 0 | 0 | 0.357 |
| adam_neuralsat_default | unbounded | 831 | 0.23 | 12 | 18.1 | 16.6 | 17.7 | 27.54 | 0 | 0 | - |
| adam_neuralsat_default+single_cut | unbounded | 831 | 0.23 | 12 | 18.1 | 16.6 | 17.7 | 25.44 | 0 | 0 | - |
| bold_adam | unbounded | 831 | 0.65 | 11 | 14.3 | 12.7 | 13.7 | 14.61 | 0 | 0 | - |
| level_d1_m10 | unbounded | 831 | 1.00 | 5 | 5.91 | 11.6 | 4.91 | 14.65 | 0 | 0 | - |
| level_d1_m3 | unbounded | 831 | 0.99 | 5 | 6.26 | 11.2 | 5.27 | 12.32 | 0 | 0 | - |
| polyak_d1_adamprec | unbounded | 831 | 0.37 | 11 | 16.8 | 13.2 | 16.4 | 17.84 | 0 | 0 | - |
| adam_neuralsat_default | borderline | 4 | 0.00 | - | 20 | - | 20 | 0.13 | 0 | 0 | 0.0135 |
| adam_neuralsat_default+single_cut | borderline | 4 | 0.00 | - | 20 | - | 20 | 0.13 | 0 | 0 | 0.0135 |
| bold_adam | borderline | 4 | 0.00 | - | 20 | - | 20 | 0.10 | 0 | 0 | 0.119 |
| level_d1_m10 | borderline | 4 | 0.25 | 19 | 19.8 | 149 | 17.5 | 0.53 | 2 | 0 | 0.000409 |
| level_d1_m3 | borderline | 4 | 0.00 | - | 20 | - | 20 | 0.34 | 0 | 0 | 0.00612 |
| polyak_d1_adamprec | borderline | 4 | 0.00 | - | 20 | - | 20 | 0.10 | 0 | 0 | 0.182 |
| adam_neuralsat_default | unreachable | 2802 | 0.00 | - | 20 | - | 16.2 | 98.56 | 0 | 0 | 0.0683 |
| adam_neuralsat_default+single_cut | unreachable | 2802 | 0.00 | - | 20 | - | 8.72 | 41.19 | 1910 | 0 | 0.331 |
| bold_adam | unreachable | 2802 | 0.00 | - | 20 | - | 20 | 70.99 | 0 | 0 | 0.0758 |
| level_d1_m10 | unreachable | 2802 | 0.00 | - | 20 | - | 2.78 | 68.33 | 2794 | 0 | 1 |
| level_d1_m3 | unreachable | 2802 | 0.00 | - | 20 | - | 3.22 | 60.60 | 2762 | 0 | 1 |
| polyak_d1_adamprec | unreachable | 2802 | 0.00 | - | 20 | - | 20 | 73.03 | 0 | 0 | 1 |
| adam_neuralsat_default | trivial | 121 | 1.00 | 2 | 2 | 1.45 | 1 | 0.19 | 0 | 0 | 1 |
| adam_neuralsat_default+single_cut | trivial | 121 | 1.00 | 2 | 2 | 1.47 | 1 | 0.19 | 0 | 0 | 1 |
| bold_adam | trivial | 121 | 1.00 | 2 | 2 | 1.3 | 1 | 0.16 | 0 | 0 | 1 |
| level_d1_m10 | trivial | 121 | 1.00 | 2 | 2 | 1.65 | 1 | 0.20 | 0 | 0 | 1 |
| level_d1_m3 | trivial | 121 | 1.00 | 2 | 2 | 1.6 | 1 | 0.19 | 0 | 0 | 1 |
| polyak_d1_adamprec | trivial | 121 | 1.00 | 2 | 2 | 1.29 | 1 | 0.16 | 0 | 0 | 1 |
| adam_neuralsat_default | unknown | 2 | 0.50 | 10 | 15 | 15.4 | 14.5 | 0.05 | 0 | 0 | - |
| adam_neuralsat_default+single_cut | unknown | 2 | 0.50 | 10 | 15 | 15.1 | 14.5 | 0.05 | 0 | 0 | - |
| bold_adam | unknown | 2 | 0.50 | 6 | 13 | 6.55 | 12.5 | 0.03 | 0 | 0 | - |
| level_d1_m10 | unknown | 2 | 1.00 | 4.5 | 4.5 | 11.9 | 3.5 | 0.02 | 0 | 0 | - |
| level_d1_m3 | unknown | 2 | 1.00 | 4.5 | 4.5 | 11.8 | 3.5 | 0.02 | 0 | 0 | - |
| polyak_d1_adamprec | unknown | 2 | 0.50 | 6 | 13 | 6.54 | 12.5 | 0.03 | 0 | 0 | - |
