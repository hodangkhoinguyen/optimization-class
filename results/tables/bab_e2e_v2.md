Source: `results/raw/bab_e2e_v2.jsonl`

Reference: `adam_neuralsat_default`; ratios < 1 mean faster/fewer than reference (geometric mean over instances verified by both).

| method | verified | timeout/unknown | both verified | gmean time ratio | gmean domains ratio | opt-time share | ms opt per domain | futile stops |
|---|---|---|---|---|---|---|---|---|
| adam_abcrown_mnistfc | 22 | 32 | 22 | 1.053 | 1.017 | 0.43 | 26.3 | 0 |
| adam_neuralsat_default | 23 | 31 | 23 | 1.000 | 1.000 | 0.41 | 24.4 | 0 |
| adam_neuralsat_default+single_cut | 23 | 31 | 23 | 0.951 | 1.001 | 0.37 | 20.7 | 3406 |
| polyak_d1 | 22 | 32 | 22 | 1.023 | 1.013 | 0.41 | 22.0 | 0 |
| polyak_d0.5+single_cut | 21 | 33 | 21 | 0.943 | 1.023 | 0.40 | 18.6 | 2531 |
| subgrad_sqrt | 23 | 31 | 23 | 1.041 | 1.002 | 0.40 | 23.4 | 0 |
| smooth_agd_r0.05 | 23 | 31 | 23 | 1.069 | 1.011 | 0.41 | 26.5 | 0 |
