30 instances with all of ['badam_abcrown_mnistfc_cg', 'badam_abcrown_mnistfc_it100_nopat_cg', 'bxlevel_best_m10_f32_lines_cg', 'bselect_lines_cg']

| method | verified | falsified | sum time (s) | domains | subdomain evals | futile stops | median open (unsolved) | gmean time / badam_abcrown_mnistfc_cg (both verified, ref >= 1s) |
|---|---|---|---|---|---|---|---|---|
| badam_abcrown_mnistfc_cg | 8/30 | 0 | 1349 | 75951864 | 1026143327 | 0 | 964708 | 1.00 (n=8) |
| badam_abcrown_mnistfc_it100_nopat_cg | 15/30 | 0 | 1155 | 13231744 | 1099598713 | 0 | 257716 | 2.62 (n=8) |
| bxlevel_best_m10_f32_lines_cg | 14/30 | 0 | 1068 | 23843844 | 357563332 | 0 | 201540 | 1.37 (n=8) |
| bselect_lines_cg | 14/30 | 0 | 1075 | 21906516 | 324745917 | 0 | 168374 | 1.30 (n=8) |

Instances verified by a strict subset of methods:
- badam_abcrown_mnistfc_it100_nopat_cg, bselect_lines_cg, bxlevel_best_m10_f32_lines_cg: 5
- badam_abcrown_mnistfc_it100_nopat_cg, bxlevel_best_m10_f32_lines_cg: 1
- badam_abcrown_mnistfc_it100_nopat_cg, bselect_lines_cg: 1
