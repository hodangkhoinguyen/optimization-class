Source: `results/raw/bab_e2e_run3_time.jsonl`

Reference: `adam_neuralsat_default`; ratios < 1 mean faster/fewer than reference (geometric mean over instances verified by both).

| method | verified | timeout/unknown | both verified | gmean time ratio | gmean domains ratio | opt-time share | ms opt per domain | futile stops |
|---|---|---|---|---|---|---|---|---|
| adam_neuralsat_default | 33 | 21 | 33 | 1.000 | 1.000 | 0.39 | 21.4 | 0 |
| adam_neuralsat_default+single_cut | 33 | 21 | 33 | 0.956 | 0.999 | 0.40 | 20.5 | 9098 |
| xlevel_d1_m3 | 34 | 20 | 33 | 0.814 | 0.967 | 0.44 | 23.7 | 21940 |
| xlevel_d2_m3 | 32 | 22 | 32 | 0.899 | 1.019 | 0.43 | 25.2 | 16463 |
| level_d1_m3 | 34 | 20 | 33 | 0.927 | 0.966 | 0.64 | 56.7 | 16427 |
