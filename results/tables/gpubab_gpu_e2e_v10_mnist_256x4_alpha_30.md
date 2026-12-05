30 instances with all of ['badam_neuralsat_cg', 'badam_abcrown_mnistfc_cg', 'bxlevel_best_m10_f32_lines_cg']

| method | verified | falsified | sum time (s) | domains | subdomain evals | futile stops | median open (unsolved) | gmean time / badam_abcrown_mnistfc_cg (both verified, ref >= 1s) |
|---|---|---|---|---|---|---|---|---|
| badam_neuralsat_cg | 8/30 | 0 | 1389 | 80038918 | 961683528 | 0 | 652420 | 0.97 (n=7) |
| badam_abcrown_mnistfc_cg | 8/30 | 0 | 1351 | 74456824 | 1006340403 | 0 | 936325 | 1.00 (n=8) |
| bxlevel_best_m10_f32_lines_cg | 14/30 | 0 | 1071 | 23495684 | 352452583 | 0 | 199850 | 1.35 (n=8) |

Instances verified by a strict subset of methods:
- bxlevel_best_m10_f32_lines_cg: 5
- badam_neuralsat_cg, bxlevel_best_m10_f32_lines_cg: 1
- badam_abcrown_mnistfc_cg, bxlevel_best_m10_f32_lines_cg: 1
