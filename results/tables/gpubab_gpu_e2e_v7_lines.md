54 instances with all of ['badam_neuralsat_cg', 'badam_abcrown_mnistfc_cg', 'bxlevel_best_m10_f32_lines_cg']

| method | verified | falsified | sum time (s) | domains | subdomain evals | futile stops | median open (unsolved) | gmean time / badam_abcrown_mnistfc_cg (both verified, ref >= 1s) |
|---|---|---|---|---|---|---|---|---|
| badam_neuralsat_cg | 38/54 | 2 | 881 | 49663514 | 606244623 | 0 | 523658 | 1.22 (n=3) |
| badam_abcrown_mnistfc_cg | 40/54 | 1 | 757 | 40794738 | 587411806 | 0 | 957153 | 1.00 (n=5) |
| bxlevel_best_m10_f32_lines_cg | 43/54 | 11 | 172 | 3571806 | 28261839 | 1050505 | 0 | 1.51 (n=5) |

Instances verified by a strict subset of methods:
- bxlevel_best_m10_f32_lines_cg: 3
- badam_abcrown_mnistfc_cg, bxlevel_best_m10_f32_lines_cg: 2
