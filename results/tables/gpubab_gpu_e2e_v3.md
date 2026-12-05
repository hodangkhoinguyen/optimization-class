54 instances with all of ['badam_neuralsat', 'badam_abcrown_mnistfc', 'bxlevel_compiled', 'bxlevel']

| method | verified | sum time (s) | domains | subdomain evals | futile stops | median open (unsolved) | gmean time / badam_neuralsat (both verified, ref >= 1s) |
|---|---|---|---|---|---|---|---|
| badam_neuralsat | 38/54 | 978 | 6562856 | 81457428 | 0 | 112061 | 1.00 (n=20) |
| badam_abcrown_mnistfc | 41/54 | 905 | 5403612 | 76066631 | 0 | 148703 | 1.05 (n=20) |
| bxlevel_compiled | 36/54 | 963 | 2590712 | 30142486 | 413464 | 8091 | 1.20 (n=18) |
| bxlevel | 36/54 | 1099 | 2314904 | 26246516 | 408651 | 7094 | 2.92 (n=18) |

Instances verified by a strict subset of methods:
- badam_abcrown_mnistfc, badam_neuralsat: 2
- badam_abcrown_mnistfc: 3
