54 instances with all of ['badam_abcrown_mnistfc_cg', 'badam_abcrown_mnistfc_it100_nopat_cg', 'bxlevel_best_m10_f32_lines_cg', 'bselect_lines_cg']

| method | verified | falsified | sum time (s) | domains | subdomain evals | futile stops | median open (unsolved) | gmean time / badam_abcrown_mnistfc_cg (both verified, ref >= 1s) |
|---|---|---|---|---|---|---|---|---|
| badam_abcrown_mnistfc_cg | 41/54 | 1 | 742 | 33587632 | 419042779 | 0 | 139610 | 1.00 (n=3) |
| badam_abcrown_mnistfc_it100_nopat_cg | 43/54 | 9 | 376 | 4326770 | 327698391 | 0 | 198804 | 3.82 (n=3) |
| bxlevel_best_m10_f32_lines_cg | 43/54 | 11 | 104 | 1259750 | 11596365 | 303981 | 0 | 1.75 (n=3) |
| bselect_lines_cg | 43/54 | 11 | 130 | 1776212 | 18763419 | 246365 | 0 | 1.73 (n=3) |

Instances verified by a strict subset of methods:
- badam_abcrown_mnistfc_it100_nopat_cg, bselect_lines_cg, bxlevel_best_m10_f32_lines_cg: 2
