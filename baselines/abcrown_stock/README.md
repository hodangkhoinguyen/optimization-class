# Stock alpha-beta-CROWN baseline runs on mnist_fc

These are reference outputs from **unmodified** alpha-beta-CROWN, for later regression tests (project README §3.2: "First reproduce a few stock verification results without modifications").
No file in `../upstream/alpha-beta-CROWN` was edited. The runs set `PYTHONDONTWRITEBYTECODE=1`, so they also did not write `__pycache__` into the clone. `git status --ignored` in the clone and in its submodule was clean after the runs.

**Status (2026-11-05):** all runs finished, but **on CPU only**. The RTX 5090 was not usable when the main run started, and it later failed again in the middle of a run (see "GPU problem" below). Wall times are therefore CPU times on a Threadripper PRO 3995WX. They are not comparable to GPU numbers.

## Directory layout

| Path | Contents |
| --- | --- |
| `mnistfc_stock.yaml` | Config copied from upstream `exp_configs/vnncomp22/mnistfc.yaml`. Every changed line is tagged `# LOCAL:`. |
| `mnistfc_bab_variant.yaml` | **Not stock.** Same as `mnistfc_stock.yaml` except `complete_verifier: bab` instead of `bab-refine`, so it runs plain beta-CROWN BaB without Gurobi MIP refinement. |
| `run_stock.sh` | Runner. It writes `<OUT>/<instance>.log`, `<instance>.out.pkl` (abcrown's own results pickle), `wall_times.tsv`, `provenance.txt`, `summary.csv` and `bab_optimizer_settings.yaml`. |
| `summarize.py` | Log parser that `run_stock.sh` calls. It builds the summary CSV and pulls the optimizer settings out of the printed config dump. |
| `results/` | Stock-config run: 7 instances. |
| `results_bab_variant/` | Variant run: 5 instances. |
| `screening/` | Screening logs from attack plus alpha-CROWN only (`--complete_verifier skip`), used to choose the instances. Diagnostic only, not a baseline. |
| `aborted_bab_variant_flaky_gpu/` | First try at the variant run. `DEVICE=auto` picked `cuda` while the GPU briefly worked, and then CUDA failed mid-run. Kept only as evidence; do not use as a baseline. |
| `pyshim/vnnlib/` | Copy of the `vnnlib==1.0.2` package. It is needed only so that upstream's unconditional `import vnnlib` succeeds (see deviation D6). |
| `work/mnist_fc/` | Local mirror of the benchmark: a copy of `instances.csv`, an `onnx` directory symlink, and per-file vnnlib symlinks. abcrown writes its `*.vnnlib.compiled` parse caches here, so the shared benchmark directory stays untouched. |

## Exact commands

```bash
cd /storage/nguyenho/optimization/baselines/abcrown_stock
# 1) Stock config. DEVICE=auto resolved to cpu at 22:59 because CUDA was unavailable.
./run_stock.sh > run_stock.console.log 2>&1                 # rows 0 18 24 25 29 36 38 (default)
#    (console log later moved to results/console.log)
# 2) Non-stock bab-only variant, forced to CPU
DEVICE=cpu CONFIG=$PWD/mnistfc_bab_variant.yaml OUT=$PWD/results_bab_variant \
  ./run_stock.sh 24 25 29 36 38 > run_bab_variant.console.log 2>&1
#    (console log later moved to results_bab_variant/console.log)
```

To reproduce these CPU baselines, run `DEVICE=cpu ./run_stock.sh` (the default selection) and the variant command above. Leave `DEVICE` unset, or set it to `cuda`, only once the GPU works reliably.

Each instance runs as its own process. The exact abcrown invocation is the first line of each log. For example, row 25:

```bash
cd results && PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=/storage/nguyenho/optimization/baselines/upstream/alpha-beta-CROWN/auto_LiRPA:/storage/nguyenho/optimization/baselines/upstream/alpha-beta-CROWN/complete_verifier:/storage/nguyenho/optimization/baselines/abcrown_stock/pyshim \
timeout --kill-after=30 240 /home/nguyenho/miniconda3/envs/abcrown26/bin/python \
  /storage/nguyenho/optimization/baselines/upstream/alpha-beta-CROWN/complete_verifier/abcrown.py \
  --config /storage/nguyenho/optimization/baselines/abcrown_stock/mnistfc_stock.yaml \
  --root_path /storage/nguyenho/optimization/baselines/abcrown_stock/work/mnist_fc \
  --device cpu --start 25 --end 26 \
  --results_file .../results/mnist-net_256x2__prop_10_0.05.out.pkl \
  --cex_path .../results/mnist-net_256x2__prop_10_0.05.cex.txt
```

`--start/--end` index the 0-based rows of `mnist_fc/instances.csv`. The outer `timeout 240` is only a safety net and was never hit; abcrown's own limit is 120 s.

## Provenance

| Item | Value |
| --- | --- |
| alpha-beta-CROWN | `b58d83ccb32469fc7ae9304fa1d33568ea76b00e` (clean, 0 changed paths) |
| auto_LiRPA submodule | `e3930353a3589f7d10879f1e71223d1eefb57196` |
| **auto_LiRPA actually imported** | `.../alpha-beta-CROWN/complete_verifier/auto_LiRPA/__init__.py`. That is a symlink in the clone resolving to `.../alpha-beta-CROWN/auto_LiRPA/auto_LiRPA/__init__.py`, which reports `__version__` 0.8.0. The site-packages `auto_LiRPA 0.7.2` in abcrown26 is shadowed. It was checked with the same `sys.path` order that `python abcrown.py` sees: script directory first, then `PYTHONPATH`. See `results/provenance.txt`. |
| Benchmark | `/storage/nguyenho/optimization/benchmark/vnncomp/mnist_fc`, from Benchmarks_fc `2de02c9a335a5ec8803675f05f8b0caa6dde6288` (per `SOURCES.txt`) |
| Python / env | 3.11.14, conda env `abcrown26` (not modified) |
| torch | 2.8.0+cu128 (CUDA 12.8 build, cuDNN 91002). In the runs, `torch.get_num_threads()` = 64 and `cuda_available` = False. |
| Other packages | numpy 1.26.4, onnx 1.17.0, onnxruntime 1.23.2, onnx2pytorch 0.4.1, scipy 1.16.3, gurobipy 12.0.0 (academic license, "expires 2027-10-21" per log) |
| `vnnlib` | 1.0.2 cp311, copied from the `hybrid-invprop` env into `pyshim/`. sha256 values are in `pyshim/SHA256SUMS`. |
| Host | `Sushi`, Debian 12, kernel 6.1.0-37-amd64, AMD Ryzen Threadripper PRO 3995WX (64 cores / 128 threads), 125 GiB RAM |
| GPU | NVIDIA GeForce RTX 5090 (PCI 0000:41:00.0, UUID GPU-2d1e3dcb-…), driver 580.65.06, `nvidia-smi` CUDA Version 13.0 |
| Config sha256 | stock `cc77a502…cc7f`, variant `fc8f0f58…7c11` (full values in each `provenance.txt`) |

### GPU problem

The GPU failed on and off during this session:

- **22:52.** `nvidia-smi` reported "No devices were found", also outside the sandbox. `nvidia-smi -L` still listed the RTX 5090. `torch.cuda.is_available()` returned False with "CUDA unknown error".
- **22:59 (main run).** Same state, so `DEVICE=auto` resolved to `cpu`.
- **23:01:58.** `nvidia-smi` worked normally (0 MiB used, P0, 29 °C).
- **About 23:02.** One variant instance ran on `cuda:0`. The instances just before it had died at `torch.Tensor(...).to('cuda')` with `RuntimeError: CUDA unknown error`; see `aborted_bab_variant_flaky_gpu/`.
- **23:05.** `torch.cuda.is_available()` was False again, and even `nvidia-smi -L` said "No devices found".

This looks like a driver or hardware fault, such as the GPU dropping off the bus, and probably needs a GPU reset or reboot by an administrator. Nothing was changed to work around it except running on CPU.

## Deviations from upstream (complete list)

| # | Deviation | Reason / effect |
| --- | --- | --- |
| D1 | `general.root_path`: `../../vnncomp2022_benchmarks/benchmarks/mnist_fc` → local mirror `work/mnist_fc` (absolute path passed with `--root_path`) | Local paths. The mirror symlinks the same onnx and vnnlib files, so abcrown's `.compiled` caches land in this directory and not in the shared benchmark. |
| D2 | `general.device: cuda` written explicitly in the YAML; `--device cpu` passed on the command line for every run | The GPU was unavailable (see above). **All results are CPU results.** Note that alpha-CROWN in the incomplete phase has a wall-clock cap (`alpha-crown.max_time` = 1.0 × timeout), so the device can affect results in principle. |
| D3 | `bab.override_timeout: 120` added | Caps each instance at 120 s. The CSV specifies 120 s for 256x2 and 300 s for 256x4. The 256x4 instances therefore had less time than in VNN-COMP. |
| D4 | Instance selection: `--start R --end R+1` per process, in place of upstream `data.start: 30, end: 90` | Upstream `mnistfc.yaml` covers only 256x4 and 256x6 (rows 30–89). Upstream verifies **256x2 (rows 0–29) with a different config, `mnistfc_small.yaml`, which uses `complete_verifier: mip` (pure Gurobi MIP, no BaB)**. Here 256x2 runs under `mnistfc.yaml` (`bab-refine`) so that BaB can be reached. The 256x2 rows are therefore not the configuration upstream used for them in VNN-COMP. |
| D5 | `--results_file`, `--cex_path` set per instance | Output locations only. They have no effect on verification. |
| D6 | `vnnlib` package supplied through `PYTHONPATH` (`pyshim/`) | Upstream `read_vnnlib2.py:35` does `import vnnlib` unconditionally, and abcrown26 does not have the package, so abcrown.py failed at import with `ModuleNotFoundError: No module named 'vnnlib'`. Nothing was pip-installed. The cp311 build from the `hybrid-invprop` env was copied in instead. It is used only for VNN-LIB **2.x** files (`loading.py:36`). The mnist_fc specs have no version header, so they are VNN-LIB 1.0 and were parsed by upstream `read_vnnlib.py` (the logs confirm "Precompiled vnnlib file found …"). **The abcrown26 env needs `pip install vnnlib==1.0.2`** if you want to drop the shim; that is not done here. |
| D7 | `PYTHONDONTWRITEBYTECODE=1` | Keeps the clone free of `__pycache__`. No behavioral effect. |
| D8 | `mnistfc_bab_variant.yaml`: `complete_verifier: bab` | **Variant only, clearly non-stock.** Isolates beta-CROWN BaB. |

No solver, BaB, attack, or optimizer hyperparameter was changed in the stock config.

## Instance selection

`screening/` holds runs of the stock config with `--complete_verifier skip` (PGD attack plus alpha-CROWN only, CPU) on rows 15–59.

- 256x2 at eps 0.05: rows 24, 25, 26 and 29 were "unknown" after the incomplete phase. Rows 18, 22 and 28 were safe-incomplete. The rest were unsafe-pgd.
- 256x4 at eps 0.03 (rows 30–44): rows 36 and 38 were unknown, row 31 was unsafe-pgd, and all others were safe-incomplete.
- 256x4 at eps 0.05: mostly unknown.

The selection was:

- **Easy:** row 0 (256x2 prop_0, eps 0.03) and row 18 (256x2 prop_3, eps 0.05).
- **Not closed by incomplete verification:** 256x2 rows 24, 25 and 29; 256x4 rows 36 and 38.

## Results — stock config (`results/summary.csv`, CPU, timeout 120 s)

| CSV row | Instance | Result | abcrown status | abcrown time (s) | wall time (s) | MIP refine (s) | BaB domains visited |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | mnist-net_256x2 / prop_0_0.03 | verified | safe-incomplete | 1.50 | 5.34 | – | – (no BaB) |
| 18 | mnist-net_256x2 / prop_3_0.05 | verified | safe-incomplete | 2.50 | 6.40 | – | – (no BaB) |
| 24 | mnist-net_256x2 / prop_9_0.05 | verified | safe-incomplete-refine | 5.35 | 9.25 | 1.99 | – (no BaB) |
| 25 | mnist-net_256x2 / prop_10_0.05 | verified | safe (BaB) | 5.04 | 8.69 | 2.14 | 512 (2 rounds, BaB 0.36 s) |
| 29 | mnist-net_256x2 / prop_14_0.05 | verified | safe-incomplete-refine | 4.17 | 7.85 | 1.97 | – (no BaB) |
| 36 | mnist-net_256x4 / prop_6_0.03 | verified | safe (BaB) | 91.71 | 95.28 | 85.71 | 544 (2 rounds, BaB 0.39 s) |
| 38 | mnist-net_256x4 / prop_8_0.03 | verified | safe-incomplete-refine | 12.86 | 16.53 | 8.87 | – (no BaB) |

How to read the columns:

- **abcrown time** is abcrown's own "Result: … in X seconds", measured from instance start.
- **wall time** covers the whole process, including Python, torch and model start-up, about 3.5 s.
- **MIP refine** is from "MIP finished with X s".
- **BaB domains** is `bab_ret` from the results pickle, which matches the last "N domains visited" line.
- **BaB time** is from `bab_ret[0][3]`.
- None of the 7 instances timed out, and none was unsafe.

**Observation relevant to the research question:** with the stock `bab-refine` config, the beta-CROWN BaB phase is a very small part of runtime. On row 36, BaB took 0.39 s against 85.7 s of Gurobi MIP refinement. Three of the five hard instances were closed by MIP-refined bounds before BaB started. Stock mnist_fc runs therefore give little signal about BaB beta optimization.

## Results — NON-STOCK bab-only variant (`results_bab_variant/summary.csv`, CPU, timeout 120 s)

| CSV row | Instance | Result | abcrown status | abcrown time (s) | wall time (s) | BaB domains visited | BaB rounds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 24 | mnist-net_256x2 / prop_9_0.05 | verified | safe | 2.37 | 5.96 | 256 | 1 |
| 25 | mnist-net_256x2 / prop_10_0.05 | verified | safe | 2.70 | 6.33 | 896 | 3 |
| 29 | mnist-net_256x2 / prop_14_0.05 | verified | safe | 2.37 | 6.04 | 256 | 1 |
| 36 | mnist-net_256x4 / prop_6_0.03 | **timeout** | unknown | 120.56 | 125.16 | 126776 | 20 (50079 domains left, worst lb−rhs −2.13) |
| 38 | mnist-net_256x4 / prop_8_0.03 | verified | safe | 24.65 | 28.80 | 19366 | 38 |

Without MIP refinement, rows 36 and 38 become real BaB workloads. These are better candidates for studying the beta optimizer, and row 36 is verifiable in about 92 s with `bab-refine` but not within 120 s with pure BaB on CPU.

## BaB beta-optimizer settings actually used

These come from the "Configurations:" dump that abcrown prints at start-up (`results/bab_optimizer_settings.yaml`). The values were identical in all 7 stock logs, and the variant differs only in `complete_verifier`.

- **`solver.beta-crown`** (BaB bound optimization): `optimizer: adam`, `lr_beta: 0.03` (set by the upstream mnistfc config), `lr_alpha: 0.01`, `iteration: 20` (set by the config), `lr_decay: 0.98`, `beta: true`, `beta_warmup: true`, `enable_opt_interm_bounds: false` (set by the config), `all_node_split_LP: false`.
- **`solver`:** `bound_prop_method: alpha-crown`, `batch_size: 4096` (config; `auto_enlarge_batch_size: true`), `start_save_best: -1` (config, so the best bound is kept from iteration 0), `early_stop_patience: 10`.
- **`solver.alpha-crown`** (incomplete phase, before BaB): `lr_alpha: 0.1`, `iteration: 100`, `lr_decay: 0.98`, `share_alphas: false`, `max_time: 1.0`, `alpha_dtype: float16`. Two facts about these:
  - `beta_CROWN_solver.py:1035` sets the cap to `max_time * bab.timeout`, so the alpha phase is capped at 120 s, not 1 s.
- **`bab`:** `pruning_in_iteration: true` (ratio 0.2), `cut.enabled: false`, branching `kfsb` with `candidates: 5` and `reduceop: max` (both from config). `decision_thresh` is 0 (default).
  - The dump shows `bab.timeout: 360`; that is the pre-CSV default. The effective limit was 120, as the logs say ("Overriding timeout: 120").
- **`general`:** `seed: 100`, `deterministic: false`, `double_fp: false` (float32), `loss_reduction_func: sum`.
- **`solver.mip`** (`bab-refine` only): `parallel_solvers: 32`, `solver_threads: 1`, `refine_neuron_timeout: 15`, `refine_neuron_time_percentage: 0.8`, `mip_solver: gurobi`.
- **Code path:** `complete_verifier/beta_CROWN_solver.py:1017-1053` (`set_crown_bound_opts`) passes `optimizer`, `lr_beta`, `lr_alpha`, `iteration`, `lr_decay`, `start_save_best` and `pruning_in_iteration` into auto_LiRPA `optimize_bound_args`. That call merges them with `set_bound_opts` (dict `update`) over `auto_LiRPA/optimized_bounds.py:33` `default_optimize_bound_args`, where the defaults are `lr_beta` 0.05, `start_save_best` 0.5, `early_stop_patience` 10 and `keep_best` True.

## Caveats

- **Device:** CPU only. With CUDA, timings and possibly the domain counts will differ: the alpha phase has a time cap, and batch auto-enlargement depends on memory.
- **Repeats:** each instance ran once, with no repeats or variance estimates. `deterministic: false` is the stock setting.
- **Stale `__pycache__`:** other processes also import auto_LiRPA from the clone without `PYTHONDONTWRITEBYTECODE`. One was another experiment, `concavity_search_v3.py`, seen running at 23:06. They write the git-ignored `auto_LiRPA/auto_LiRPA/__pycache__` (seen at 22:59:18 and again at 23:06:40). These runs set the flag, and `complete_verifier/` stayed free of pycache. The bytecode caches from an early smoke test, and from those other processes, were removed once at 23:06. The ones that exist now come from the other processes. No tracked file was ever changed: `git status` shows only ignored `__pycache__`.
