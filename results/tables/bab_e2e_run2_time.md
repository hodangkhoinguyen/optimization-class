Source: `results/raw/bab_e2e_run2_time.jsonl`

Reference: `adam_neuralsat_default`; ratios < 1 mean faster/fewer than reference (geometric mean over instances verified by both).

| method | verified | timeout/unknown | both verified | gmean time ratio | gmean domains ratio | opt-time share | ms opt per domain | futile stops |
|---|---|---|---|---|---|---|---|---|
| adam_neuralsat_default | 33 | 21 | 33 | 1.000 | 1.000 | 0.40 | 24.8 | 0 |
| adam_neuralsat_default+single_cut | 33 | 21 | 33 | 1.020 | 1.000 | 0.37 | 24.7 | 9164 |
| level_d1_m3 | 31 | 23 | 31 | 1.103 | 0.971 | 0.57 | 65.0 | 15114 |
| bold_adam+single_cut | 33 | 21 | 32 | 1.007 | 0.980 | 0.36 | 22.4 | 12279 |
