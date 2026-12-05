Source: `results/raw/micro_mnist_256x2_test_e20_fut.jsonl`

| method | stratum | n | cert. frac | median evals→cert | mean evals (censored) | median ms→cert | mean evals spent | total s | futile stops | FALSE futile | median rel. gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| adam_abcrown_mnistfc+single_cut | ALL | 3762 | 0.08 | 2 | 18.9 | 4.87 | 12.4 | 145.32 | 1592 | 0 | 0.208 |
| adam_neuralsat_default | ALL | 3762 | 0.12 | 6 | 18.5 | 12.7 | 16 | 171.05 | 0 | 0 | 0.114 |
| adam_neuralsat_default+region_cut_fast | ALL | 3762 | 0.12 | 6 | 18.5 | 47.9 | 9.58 | 265.33 | 1951 | 0 | 0.813 |
| adam_neuralsat_default+single_cut | ALL | 3762 | 0.12 | 6 | 18.5 | 13.4 | 11.4 | 127.91 | 1594 | 0 | 0.404 |
| polyak_d0.5+region_cut_fast | ALL | 3762 | 0.11 | 6 | 18.7 | 41.6 | 10.8 | 340.73 | 1709 | 0 | 0.962 |
| polyak_d0.5+single_cut | ALL | 3762 | 0.11 | 6 | 18.7 | 8.91 | 13.7 | 101.57 | 1190 | 0 | 0.424 |
| adam_abcrown_mnistfc+single_cut | reachable | 103 | 0.54 | 8.5 | 14.6 | 19.9 | 14 | 4.38 | 0 | 0 | 0.481 |
| adam_neuralsat_default | reachable | 103 | 0.81 | 7 | 10.3 | 13.1 | 9.54 | 2.82 | 0 | 0 | 0.347 |
| adam_neuralsat_default+region_cut_fast | reachable | 103 | 0.81 | 7 | 10.3 | 57.2 | 9.54 | 7.17 | 0 | 0 | 0.347 |
| adam_neuralsat_default+single_cut | reachable | 103 | 0.81 | 7 | 10.3 | 14.3 | 9.54 | 2.70 | 0 | 0 | 0.347 |
| polyak_d0.5+region_cut_fast | reachable | 103 | 0.57 | 10 | 15.1 | 53.4 | 14.6 | 7.92 | 0 | 0 | 0.519 |
| polyak_d0.5+single_cut | reachable | 103 | 0.57 | 10 | 15.1 | 20.1 | 14.6 | 3.15 | 0 | 0 | 0.519 |
| adam_abcrown_mnistfc+single_cut | unbounded | 892 | 0.07 | 15 | 19.5 | 33.4 | 19.3 | 54.06 | 0 | 0 | - |
| adam_neuralsat_default | unbounded | 892 | 0.23 | 11 | 18.1 | 27.2 | 17.6 | 45.20 | 0 | 0 | - |
| adam_neuralsat_default+region_cut_fast | unbounded | 892 | 0.23 | 11 | 18.1 | 67.4 | 17.6 | 87.10 | 0 | 0 | - |
| adam_neuralsat_default+single_cut | unbounded | 892 | 0.23 | 11 | 18.1 | 28.5 | 17.6 | 46.40 | 0 | 0 | - |
| polyak_d0.5+region_cut_fast | unbounded | 892 | 0.21 | 11 | 18.3 | 57.9 | 18 | 92.22 | 0 | 0 | - |
| polyak_d0.5+single_cut | unbounded | 892 | 0.21 | 11 | 18.3 | 18.1 | 18 | 31.95 | 0 | 0 | - |
| adam_abcrown_mnistfc+single_cut | borderline | 1 | 0.00 | - | 20 | - | 20 | 0.04 | 0 | 0 | 0.401 |
| adam_neuralsat_default | borderline | 1 | 0.00 | - | 20 | - | 20 | 0.05 | 0 | 0 | 0.253 |
| adam_neuralsat_default+region_cut_fast | borderline | 1 | 0.00 | - | 20 | - | 20 | 0.09 | 0 | 0 | 0.253 |
| adam_neuralsat_default+single_cut | borderline | 1 | 0.00 | - | 20 | - | 20 | 0.05 | 0 | 0 | 0.253 |
| polyak_d0.5+region_cut_fast | borderline | 1 | 0.00 | - | 20 | - | 20 | 0.18 | 0 | 0 | 0.837 |
| polyak_d0.5+single_cut | borderline | 1 | 0.00 | - | 20 | - | 20 | 0.03 | 0 | 0 | 0.837 |
| adam_abcrown_mnistfc+single_cut | unreachable | 2594 | 0.00 | - | 20 | - | 10.7 | 85.94 | 1592 | 0 | 0.164 |
| adam_neuralsat_default | unreachable | 2594 | 0.00 | - | 20 | - | 16.6 | 122.34 | 0 | 0 | 0.09 |
| adam_neuralsat_default+region_cut_fast | unreachable | 2594 | 0.00 | - | 20 | - | 7.37 | 169.77 | 1951 | 0 | 0.797 |
| adam_neuralsat_default+single_cut | unreachable | 2594 | 0.00 | - | 20 | - | 9.94 | 78.08 | 1594 | 0 | 0.351 |
| polyak_d0.5+region_cut_fast | unreachable | 2594 | 0.00 | - | 20 | - | 8.82 | 239.67 | 1709 | 0 | 0.947 |
| polyak_d0.5+single_cut | unreachable | 2594 | 0.00 | - | 20 | - | 13 | 65.81 | 1190 | 0 | 0.363 |
| adam_abcrown_mnistfc+single_cut | trivial | 167 | 1.00 | 2 | 2 | 3.09 | 1 | 0.58 | 0 | 0 | 1 |
| adam_neuralsat_default | trivial | 167 | 1.00 | 2 | 2 | 2.21 | 1 | 0.46 | 0 | 0 | 1 |
| adam_neuralsat_default+region_cut_fast | trivial | 167 | 1.00 | 2 | 2 | 3.24 | 1 | 0.62 | 0 | 0 | 1 |
| adam_neuralsat_default+single_cut | trivial | 167 | 1.00 | 2 | 2 | 2.28 | 1 | 0.49 | 0 | 0 | 1 |
| polyak_d0.5+region_cut_fast | trivial | 167 | 1.00 | 2 | 2 | 2.24 | 1 | 0.47 | 0 | 0 | 1 |
| polyak_d0.5+single_cut | trivial | 167 | 1.00 | 2 | 2 | 2 | 1 | 0.40 | 0 | 0 | 1 |
| adam_abcrown_mnistfc+single_cut | unknown | 5 | 0.20 | 20 | 20 | 35.9 | 19.8 | 0.32 | 0 | 0 | - |
| adam_neuralsat_default | unknown | 5 | 0.60 | 9 | 15.6 | 26.7 | 15 | 0.17 | 0 | 0 | - |
| adam_neuralsat_default+region_cut_fast | unknown | 5 | 0.60 | 9 | 15.6 | 94.3 | 15 | 0.58 | 0 | 0 | - |
| adam_neuralsat_default+single_cut | unknown | 5 | 0.60 | 9 | 15.6 | 29.2 | 15 | 0.18 | 0 | 0 | - |
| polyak_d0.5+region_cut_fast | unknown | 5 | 0.20 | 11 | 18.2 | 54.8 | 18 | 0.29 | 0 | 0 | - |
| polyak_d0.5+single_cut | unknown | 5 | 0.20 | 11 | 18.2 | 19.8 | 18 | 0.23 | 0 | 0 | - |
