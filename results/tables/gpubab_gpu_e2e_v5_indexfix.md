54 instances with all of ['badam_neuralsat', 'badam_abcrown_mnistfc', 'bxlevel_compiled', 'bxlevel_best_m10_compiled']

| method | verified | falsified | sum time (s) | domains | subdomain evals | futile stops | median open (unsolved) | gmean time / badam_abcrown_mnistfc (both verified, ref >= 1s) |
|---|---|---|---|---|---|---|---|---|
| badam_neuralsat | 38/54 | 0 | 944 | 24239002 | 297192601 | 0 | 319800 | 1.04 (n=20) |
| badam_abcrown_mnistfc | 41/54 | 0 | 797 | 15816910 | 228505631 | 0 | 376493 | 1.00 (n=23) |
| bxlevel_compiled | 36/54 | 0 | 902 | 3022864 | 36513938 | 415950 | 9972 | 1.26 (n=18) |
| bxlevel_best_m10_compiled | 41/54 | 0 | 755 | 3051338 | 24066260 | 923000 | 3577 | 1.21 (n=23) |

Instances verified by a strict subset of methods:
- badam_abcrown_mnistfc, badam_neuralsat, bxlevel_best_m10_compiled: 2
- badam_abcrown_mnistfc, bxlevel_best_m10_compiled: 3
