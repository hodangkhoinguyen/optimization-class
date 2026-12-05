54 instances with all of ['badam_neuralsat_cg', 'badam_abcrown_mnistfc_cg', 'bxlevel_best_m10_f32_lines_cg']

| method | verified | falsified | sum time (s) | domains | subdomain evals | futile stops | median open (unsolved) | gmean time / badam_abcrown_mnistfc_cg (both verified, ref >= 1s) |
|---|---|---|---|---|---|---|---|---|
| badam_neuralsat_cg | 40/54 | 2 | 748 | 34354794 | 402825689 | 0 | 231180 | 1.04 (n=2) |
| badam_abcrown_mnistfc_cg | 41/54 | 1 | 742 | 32887672 | 410391876 | 0 | 138644 | 1.00 (n=3) |
| bxlevel_best_m10_f32_lines_cg | 43/54 | 11 | 105 | 1255934 | 11499212 | 306057 | 0 | 1.75 (n=3) |

Instances verified by a strict subset of methods:
- bxlevel_best_m10_f32_lines_cg: 2
- badam_abcrown_mnistfc_cg, bxlevel_best_m10_f32_lines_cg: 1
