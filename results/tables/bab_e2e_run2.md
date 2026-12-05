Source: `results/raw/bab_e2e_run2.jsonl`

Reference: `adam_neuralsat_default`; ratios < 1 mean faster/fewer than reference (geometric mean over instances verified by both).

| method | verified | timeout/unknown | both verified | gmean time ratio | gmean domains ratio | opt-time share | ms opt per domain | futile stops |
|---|---|---|---|---|---|---|---|---|
| adam_neuralsat_default | 23 | 31 | 23 | 1.000 | 1.000 | 0.46 | 20.8 | 0 |
| adam_neuralsat_default+single_cut | 23 | 31 | 23 | 0.947 | 1.001 | 0.42 | 17.5 | 3406 |
| adam_abcrown_mnistfc | 22 | 32 | 22 | 1.028 | 1.017 | 0.49 | 23.0 | 0 |
| level_d1_m10 | 23 | 31 | 23 | 0.991 | 0.994 | 0.62 | 43.5 | 6851 |
| level_d1_m3 | 23 | 31 | 23 | 0.986 | 0.996 | 0.59 | 37.1 | 5310 |
| bold_adam+single_cut | 23 | 31 | 23 | 0.944 | 0.999 | 0.38 | 15.5 | 3568 |
