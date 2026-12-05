Source: `results/raw/bab_e2e_v1.jsonl`

Reference: `adam_abcrown_mnistfc`; ratios < 1 mean faster/fewer than reference (geometric mean over instances verified by both).

| method | verified | timeout/unknown | both verified | gmean time ratio | gmean domains ratio | opt-time share | ms opt per domain | futile stops |
|---|---|---|---|---|---|---|---|---|
| adam_abcrown_mnistfc | 20 | 34 | 20 | 1.000 | 1.000 | 0.46 | 186.7 | 0 |
| adam_neuralsat_default | 22 | 32 | 20 | 0.634 | 0.984 | 0.44 | 189.4 | 0 |
| adam_neuralsat_default+single_cut | 23 | 31 | 20 | 0.440 | 0.985 | 0.40 | 138.3 | 3498 |
| adam_abcrown_mnistfc+single_cut | 20 | 34 | 19 | 0.470 | 0.999 | 0.42 | 149.3 | 3485 |
| polyak_d1 | 22 | 32 | 19 | 0.799 | 0.997 | 0.42 | 177.0 | 0 |
| polyak_d0.5+single_cut | 23 | 31 | 20 | 0.514 | 1.009 | 0.38 | 125.0 | 2547 |
| subgrad_sqrt | 23 | 31 | 20 | 0.504 | 0.987 | 0.35 | 67.3 | 0 |
| smooth_agd_r0.05 | 23 | 31 | 20 | 0.555 | 0.994 | 0.35 | 60.7 | 0 |
