54 instances with all of ['badam_neuralsat', 'badam_abcrown_mnistfc', 'bxlevel_compiled', 'bxlevel_best_m10_compiled']

| method | verified | sum time (s) | domains | subdomain evals | futile stops | median open (unsolved) | gmean time / badam_neuralsat (both verified, ref >= 1s) |
|---|---|---|---|---|---|---|---|
| badam_neuralsat | 38/54 | 981 | 6578478 | 81788211 | 0 | 113560 | 1.00 (n=19) |
| badam_abcrown_mnistfc | 41/54 | 916 | 5497086 | 77610878 | 0 | 150404 | 1.08 (n=19) |
| bxlevel_compiled | 36/54 | 956 | 2682934 | 31397157 | 414481 | 8958 | 1.04 (n=17) |
| bxlevel_best_m10_compiled | 41/54 | 808 | 2780960 | 21426926 | 870368 | 3552 | 0.98 (n=19) |

Instances verified by a strict subset of methods:
- badam_abcrown_mnistfc, badam_neuralsat, bxlevel_best_m10_compiled: 2
- badam_abcrown_mnistfc, bxlevel_best_m10_compiled: 3
