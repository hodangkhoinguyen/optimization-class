Source: `results/raw/micro_mnist_256x2_test_e20_center.jsonl`

| method | stratum | n | cert. frac | median evals→cert | mean evals (censored) | median ms→cert | mean evals spent | total s | futile stops | FALSE futile | median rel. gap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| xlevel_best_m10 | ALL | 3762 | 0.31 | 5 | 15.5 | 7.5 | 3.6 | 58.40 | 2585 | 0 | 1 |
| xlevel_best_m3 | ALL | 3762 | 0.29 | 5 | 15.9 | 7.4 | 4.86 | 44.80 | 2386 | 0 | 1 |
| xlevel_d1_m10 | ALL | 3762 | 0.31 | 5 | 15.5 | 7.41 | 3.52 | 44.80 | 2590 | 0 | 1 |
| xlevel_d1_m3 | ALL | 3762 | 0.31 | 5 | 15.6 | 8.03 | 4.2 | 56.83 | 2496 | 0 | 1 |
| xlevel_best_m10 | reachable | 103 | 0.99 | 4 | 4.9 | 5.18 | 3.91 | 1.40 | 0 | 0 | 0.198 |
| xlevel_best_m3 | reachable | 103 | 0.94 | 4 | 5.57 | 4.84 | 4.63 | 1.11 | 0 | 0 | 0.218 |
| xlevel_d1_m10 | reachable | 103 | 0.97 | 4 | 5.24 | 4.98 | 4.27 | 1.60 | 0 | 0 | 0.192 |
| xlevel_d1_m3 | reachable | 103 | 0.95 | 4 | 5.55 | 5.9 | 4.6 | 1.22 | 0 | 0 | 0.225 |
| xlevel_best_m10 | unbounded | 892 | 0.99 | 6 | 6.41 | 8.9 | 5.42 | 14.24 | 0 | 0 | - |
| xlevel_best_m3 | unbounded | 892 | 0.92 | 6 | 7.71 | 8.78 | 6.79 | 12.48 | 0 | 0 | - |
| xlevel_d1_m10 | unbounded | 892 | 1.00 | 6 | 6.15 | 8.35 | 5.15 | 11.11 | 0 | 0 | - |
| xlevel_d1_m3 | unbounded | 892 | 0.99 | 6 | 6.64 | 9.46 | 5.65 | 12.36 | 0 | 0 | - |
| xlevel_best_m10 | borderline | 1 | 1.00 | 13 | 13 | 47.5 | 12 | 0.05 | 0 | 0 | 0.00182 |
| xlevel_best_m3 | borderline | 1 | 1.00 | 16 | 16 | 61.1 | 15 | 0.06 | 0 | 0 | 0.00311 |
| xlevel_d1_m10 | borderline | 1 | 1.00 | 12 | 12 | 52.2 | 11 | 0.05 | 0 | 0 | 0.00609 |
| xlevel_d1_m3 | borderline | 1 | 1.00 | 14 | 14 | 42 | 13 | 0.04 | 0 | 0 | 0.000655 |
| xlevel_best_m10 | unreachable | 2594 | 0.00 | - | 20 | - | 3.13 | 42.41 | 2585 | 0 | 1 |
| xlevel_best_m3 | unreachable | 2594 | 0.00 | - | 20 | - | 4.45 | 30.84 | 2386 | 0 | 1 |
| xlevel_d1_m10 | unreachable | 2594 | 0.00 | - | 20 | - | 3.08 | 31.73 | 2590 | 0 | 1 |
| xlevel_d1_m3 | unreachable | 2594 | 0.00 | - | 20 | - | 3.89 | 42.87 | 2496 | 0 | 1 |
| xlevel_best_m10 | trivial | 167 | 1.00 | 2 | 2 | 1.4 | 1 | 0.26 | 0 | 0 | 1 |
| xlevel_best_m3 | trivial | 167 | 1.00 | 2 | 2 | 1.41 | 1 | 0.26 | 0 | 0 | 1 |
| xlevel_d1_m10 | trivial | 167 | 1.00 | 2 | 2 | 1.37 | 1 | 0.27 | 0 | 0 | 1 |
| xlevel_d1_m3 | trivial | 167 | 1.00 | 2 | 2 | 1.54 | 1 | 0.29 | 0 | 0 | 1 |
| xlevel_best_m10 | unknown | 5 | 1.00 | 6 | 5.8 | 7.6 | 4.8 | 0.04 | 0 | 0 | - |
| xlevel_best_m3 | unknown | 5 | 1.00 | 6 | 5.8 | 8.72 | 4.8 | 0.04 | 0 | 0 | - |
| xlevel_d1_m10 | unknown | 5 | 1.00 | 6 | 5.8 | 8.61 | 4.8 | 0.05 | 0 | 0 | - |
| xlevel_d1_m3 | unknown | 5 | 1.00 | 6 | 5.8 | 9.29 | 4.8 | 0.04 | 0 | 0 | - |
