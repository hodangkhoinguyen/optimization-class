#!/usr/bin/env bash
# Reproduce run-1 results (CPU, conda env abcrown26). ~40 min on a 128-core machine.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pytest tests -q
python scripts/concavity_scan.py tiny
python scripts/nonconcavity_search.py
# Stage 0
python scripts/tune.py --suite toy --max-evals 200
python scripts/run_micro.py --suite toy --split test --max-evals 200 --tag main
python scripts/summarize.py results/raw/micro_toy_test_main.jsonl
# Stage 2 (mnist_fc 256x2)
python scripts/make_suites.py tiny
python scripts/make_suites.py mnist --max-domains 100
python scripts/make_suites.py mnist --max-domains 100 --interm root
python scripts/tune.py --suite mnist_256x2 --max-evals 20 --workers 64
python scripts/run_micro.py --suite mnist_256x2 --split test --max-evals 20 --workers 64 --tag e20
python scripts/run_micro.py --suite mnist_256x2 --split test --max-evals 20 --workers 64 --tag e20_fut \
  --methods polyak_d0.5+region_cut_fast,adam_abcrown_mnistfc+single_cut,adam_neuralsat_default+single_cut,adam_neuralsat_default+region_cut_fast,adam_neuralsat_default,polyak_d0.5+single_cut
python scripts/run_micro.py --suite mnist_256x2_root --split test --max-evals 20 --workers 40 --tag e20 \
  --methods adam_abcrown_mnistfc,adam_neuralsat_default,adam_neuralsat_default+single_cut,polyak_d0.5,polyak_d1,polyak_cfm_d0.5,polyak_d0.5+single_cut,subgrad_sqrt,smooth_agd_r0.05,polyak_t0
for f in results/raw/micro_mnist_*_e20*.jsonl; do python scripts/summarize.py "$f" > /dev/null; done
# Stage 4-lite (our mini-BaB)
python scripts/run_bab.py --methods adam_abcrown_mnistfc,adam_neuralsat_default,adam_neuralsat_default+single_cut,polyak_d1,polyak_d0.5+single_cut,subgrad_sqrt,smooth_agd_r0.05 \
  --max-domains 300 --time-limit 90 --workers 24 --tag e2e_v2
python scripts/summarize_bab.py results/raw/bab_e2e_v2.jsonl adam_neuralsat_default
