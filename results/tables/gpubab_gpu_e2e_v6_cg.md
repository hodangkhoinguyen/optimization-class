54 instances with all of ['badam_neuralsat_cg', 'badam_abcrown_mnistfc_cg', 'bxlevel_best_m10_cg', 'bxlevel_best_m10_f32_cg']

| method | verified | falsified | sum time (s) | domains | subdomain evals | futile stops | median open (unsolved) | gmean time / badam_abcrown_mnistfc_cg (both verified, ref >= 1s) |
|---|---|---|---|---|---|---|---|---|
| badam_neuralsat_cg | 38/54 | 2 | 882 | 48693040 | 594694630 | 0 | 515684 | 1.22 (n=3) |
| badam_abcrown_mnistfc_cg | 40/54 | 1 | 757 | 40042746 | 577118384 | 0 | 924107 | 1.00 (n=5) |
| bxlevel_best_m10_cg | 41/54 | 6 | 619 | 2852812 | 21704310 | 903384 | 3276 | 2.41 (n=5) |
| bxlevel_best_m10_f32_cg | 41/54 | 6 | 521 | 3149158 | 24350373 | 968634 | 3625 | 1.58 (n=5) |

Instances verified by a strict subset of methods:
- bxlevel_best_m10_cg, bxlevel_best_m10_f32_cg: 1
- badam_abcrown_mnistfc_cg, bxlevel_best_m10_cg, bxlevel_best_m10_f32_cg: 2
