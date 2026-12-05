54 instances with all of ['badam_abcrown_mnistfc_it50_cg', 'badam_neuralsat_it50_cg', 'badam_abcrown_mnistfc_it100_nopat_cg', 'bxlevel_best_m10_f32_lines_cg']

| method | verified | falsified | sum time (s) | domains | subdomain evals | futile stops | median open (unsolved) | gmean time / badam_abcrown_mnistfc_it100_nopat_cg (both verified, ref >= 1s) |
|---|---|---|---|---|---|---|---|---|
| badam_abcrown_mnistfc_it50_cg | 41/54 | 2 | 767 | 24715656 | 331327954 | 0 | 50086 | 0.55 (n=22) |
| badam_neuralsat_it50_cg | 40/54 | 1 | 790 | 28758284 | 353746898 | 0 | 59814 | 0.55 (n=21) |
| badam_abcrown_mnistfc_it100_nopat_cg | 43/54 | 9 | 405 | 4308338 | 326353432 | 0 | 197869 | 1.00 (n=24) |
| bxlevel_best_m10_f32_lines_cg | 43/54 | 11 | 123 | 1259750 | 11596365 | 303981 | 0 | 0.47 (n=24) |

Instances verified by a strict subset of methods:
- badam_abcrown_mnistfc_it100_nopat_cg, bxlevel_best_m10_f32_lines_cg: 2
- badam_abcrown_mnistfc_it100_nopat_cg, badam_abcrown_mnistfc_it50_cg, bxlevel_best_m10_f32_lines_cg: 1
