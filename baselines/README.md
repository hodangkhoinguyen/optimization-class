# baselines/

| path | what |
|---|---|
| `upstream/alpha-beta-CROWN` | Unmodified clone @ `b58d83cc` (+ submodule auto_LiRPA @ `e3930353`). Code map: `notes/code_map_abcrown.md`. |
| `upstream/neuralsat` | Unmodified clone @ `c5097698`. Code map: `notes/code_map_neuralsat.md`. |
| `abcrown_stock/` | Stock alpha-beta-CROWN runs on 7 mnist_fc instances: `run_stock.sh`, configs, logs, `results/summary.csv`. All 7 verified on CPU; the GPU was unavailable. Every deviation from the upstream config is listed in its README. Also contains a plain-BaB variant (no MIP refine) for workloads where beta optimization dominates. |
| `optimizers.py` | Baseline beta optimizers on the shared frozen-problem interface: `AdamBeta` (projected Adam + ExponentialLR, clamp β>=0, optional iteration cap/patience) and `ProjectedSubgradient` (`c/(k+1)^p`, normalized). |

Presets (alpha frozen, only the beta group):

| name | lr | decay | iterations | patience | source |
|---|---|---|---|---|---|
| `adam_abcrown_default` | 0.05 | 0.98 | 50 | – | abcrown `arguments.py` defaults |
| `adam_abcrown_mnistfc` | 0.03 | 0.98 | 20 | 10 | stock abcrown run with `vnncomp22/mnistfc.yaml` |
| `adam_neuralsat_default` | 0.1 | 0.98 | 20 | 10 | NeuralSAT `abstractor/params.py` |
| `adam_tuned`, `subgrad_tuned` | grid-searched on the `val` split | | | | `scripts/tune.py`, cost in `results/tables/tuning_report_*.json` |

Differences from upstream that remain:
- Upstream Adam optimizes alpha and beta jointly. We freeze alpha (README §1 primary setting).
- Upstream runs in float32 with float16 alpha storage; we run float64 CPU.
- Upstream batches thousands of domains; we run one domain per optimizer call.
