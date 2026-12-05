# Code map: NeuralSAT beta optimization path

- Upstream: `baselines/upstream/neuralsat` @ `c5097698a32a6dc04d176dcf72b61a931b89cdac` (read-only, static reading only; nothing executed).
- Paths below are relative to `baselines/upstream/neuralsat/src/`. `AL/` = `abstractor/auto_LiRPA/`.
- Comparison target: `baselines/upstream/alpha-beta-CROWN` @ `b58d83ccb32469fc7ae9304fa1d33568ea76b00e` (`abCROWN/AL` = `auto_LiRPA/auto_LiRPA/`).
- Anything that would need a run to confirm is marked **UNVERIFIED**.

## (a) Certified bound function; is auto_LiRPA vendored?
- NeuralSAT ships its own copy of auto_LiRPA in `AL/` (`AL/__init__.py:5` `__version__='0.6.0'`; `AL/LICENSE` is the alpha-beta-CROWN team's). It is a trimmed copy: `AL/optimized_bounds.py` has 705 lines, while abCROWN's 0.8.0 version has 1276. All core imports are relative: `abstractor/abstractor.py:15-16` `from .auto_LiRPA ...`. The only top-level `import auto_LiRPA` is the example script `example/scripts/test_solver.py:15`. The pip-installed auto_LiRPA is therefore not used.
- Wrapper class: `NetworkAbstractor` (`abstractor/abstractor.py:25`, docstring "Over-approximation method alpha-beta-CROWN").
  - Root bound: `NetworkAbstractor.initialize` (`abstractor.py:223`). It calls `init_alpha` (CROWN, `:290`), then `compute_bounds(method='crown-optimized')` (`:306-313`). This is alpha only.
  - **Per-subdomain bound with beta (hidden/ReLU splitting):** `NetworkAbstractor._forward_hidden` (`abstractor.py:338-443`). It is called by `forward()` (`:554-563`) from `Verifier._parallel_dpll` step 7 (`verifier/verifier.py:458-460`). The certified bound comes from `self.net.compute_bounds(..., method=self.method, decision_thresh=double_rhs, interm_bounds=..., bound_upper=False)` (`abstractor.py:401-409`).
  - `BoundedModule.compute_bounds` (`AL/bound_general.py:977`) maps `'crown-optimized'` to `compute_optimized=True` (`:1129-1135`), which calls `_get_optimized_bounds` (`:1207-1229`, defined at `AL/optimized_bounds.py:216-607`). That function loops over `compute_bounds(... method='backward')`, which goes through `_compute_bounds_main` (`AL/bound_general.py:1277`) to `backward_general`.
  - Beta enters the linear bound in `beta_crown_backward_bound` (`AL/beta_crown.py:116-200`, matrix branch `:174-196`: `lA += scatter(-beta*sign)`, plus a bias term for non-ReLU split points). The hook is in `AL/backward_bound.py:236-239`, guarded by `use_beta_crown = optimize_bound_args['enable_beta_crown']` (`:131`).
  - The returned value is `best_ret` (`optimized_bounds.py:607`). This is the elementwise best lower bound over the iterations (see c).
- Hidden-split mode always uses `'crown-optimized'` (`heuristic/restart_heuristics.py:12-15`).
- **Beta is used only in hidden-split mode.** `_preprocess` (`verifier/utils.py:134-158`) picks input splitting when eps > 0.5, or when the input has ≤200 dims or ≤200 perturbed dims, or ≥1e5 dims. Input splitting runs `_forward_input` with `enable_beta_crown=False` (`abstractor/params.py:70-84`). The CLI flag `--force_split hidden` (`main.py:52`) overrides this choice.
- Apart from the bound, there are two non-bound ways a domain gets pruned: an LP on full assignments (`verifier/utils.py:564-616`) and SAT-style BCP with learned conflict clauses (`heuristic/util.py:236 boolean_propagation`, `:276 save_conflict_clauses`), which run in `DomainsList.add` (`heuristic/domains_list.py:293-327`).

## (b) Where beta, alpha, intermediate bounds and split masks live
- **Beta.**
  - At compute time it lives in `node.sparse_betas[0].val`, shape `(batch, max_splits_in_layer)`, fp32, `requires_grad`. The class is `SparseBeta` (`AL/beta_crown.py:13-45`, fields `val/loc/sign/bias`).
  - It is attached to the **pre-activation split nodes** `net.split_nodes`, not to the ReLU modules (`get_split_nodes`, `AL/beta_crown.py:47-63`).
  - `enable_opt_interm_bounds` defaults to False (`AL/bound_general.py:65`), so the list form `[SparseBeta]` is used (`AL/beta_crown.py:113`).
  - Built by `NetworkAbstractor.set_beta`/`reset_beta` (`abstractor/utils.py:208-235`, `:145-157`) and read back by `get_beta` (`:136-141`). `get_beta` returns a per-domain list of dicts `{layer: tensor[n_splits]}` on CPU.
  - Between BaB iterations it is stored as a Python list in `DomainsList.all_betas` (`heuristic/domains_list.py:56,111,232,322`). The root value is `None`, which becomes zeros.
- **Alpha.** Stored in `BoundRelu.alpha[start_node_name]`, shape `(2, spec, batch, *shape)`, `dtype=torch.float` (`AL/operators/relu.py:96,126,357`). Between BaB iterations:
  - Only the final-node alphas are kept (`new_slopes(..., final_name)`, `verifier/verifier.py:251`; `abstractor/utils.py:35-42`).
  - They are pulled by `get_slope` with **`half=True` by default** (`abstractor/utils.py:56-66`, called at `abstractor.py:418`), which quantizes them to fp16. They are then stored in fp32 `TensorStorage(concat_dim=2)` (`domains_list.py:87-95,350`; `helper/misc/tensor_storage.py:22`).
  - They are restored with `set_slope` (`abstractor/utils.py:70-81`), which repeats them for both children and calls `.requires_grad_()`.
- **Intermediate bounds.** `DomainsList.all_lower_bounds/all_upper_bounds` hold one `TensorStorage` per layer (`domains_list.py:103,107`). At compute time:
  - `hidden_split_idx` (`abstractor/utils.py:238-280`) doubles the parent bounds. For child 1 it sets the split neuron's lower bound to the split point (active, sign +1). For child 2 it sets the upper bound to the split point (sign −1).
  - The bounds are passed as `interm_bounds` and written into `node.lower/upper` (detached) in `_clear_and_set_new` (`AL/bound_general.py:524-531`).
  - They are read back with `get_hidden_bounds` (`abstractor/utils.py:84-111`).
- **Splits.**
  - `histories[layer] = (loc LongTensor, sign ±1, split_point)` per domain (`update_histories`, `abstractor/utils.py:184-204`).
  - They are copied into `SparseBeta.loc/sign/bias` by `apply_splits` (`AL/beta_crown.py:27-45`). Padded entries have `sign=0`, so they contribute nothing to the bound.
  - The unstable-neuron masks used by the branching heuristics come from `compute_masks` (`heuristic/util.py:21-30`, used at `domains_list.py:246`).
  - `lAs` are stored per domain for the heuristics (`domains_list.py:353`).

## (c) Optimization, projection and warm start; effective defaults during BaB
- **Settings for one beta call.** `get_beta_opt_params` (`abstractor/params.py:52-67`) sets: `enable_alpha_crown=True, enable_beta_crown=True, use_shared_alpha=Settings.share_alphas (False), fix_interm_bounds=True, iteration=20, lr_alpha=0.1, lr_beta=0.1, lr_decay=0.98, stop_criterion_func=stop_criterion_batch_any(double_rhs)`. It is applied at `abstractor.py:396`.
- **How options merge.** `set_bound_opts` dict-updates `optimize_bound_args` (`AL/bound_general.py:226-232`), so options carry over from earlier calls. The keys not set above come from `default_optimize_bound_args` (`AL/optimized_bounds.py:17-49`) or from earlier calls:
  - `optimizer='adam'` (`:28`), `keep_best=True` (`:29`)
  - `early_stop_patience=10` (`:42`), `start_save_best=0.5` (`:43`)
  - `use_float64_in_last_iteration=False` (`:44`), `max_time=1e9` (`:48`)
  - `loss_reduction_func=reduction_sum` (sum over the spec dimension, `AL/utils.py:43`), `deterministic=False`
  - `init_alpha=False`, which stays set from `get_initialize_opt_params`/`get_check_abstractor_params` (`params.py:18,42`) applied at `abstractor.py:235`
- **Root alpha-CROWN settings** (`params.py:34-49`): `iteration=100, lr_alpha=0.1, lr_decay=0.98`, no beta.
- **Alpha and beta are optimized jointly** by one `torch.optim.Adam(parameters)` (`optimized_bounds.py:294-295`; `'sgd'` with momentum 0.9 is the only alternative, `:296-297`). It has two parameter groups:
  - alpha: `{'lr': lr_alpha, 'batch_dim': 2}` (`:68`)
  - beta: `{'lr': lr_beta, 'batch_dim': 0}` (`AL/beta_crown.py:91-95`)
  - A single `ExponentialLR(opt, lr_decay)` schedule applies to both (`:303`, stepped at `:556`). Adam betas and eps are torch defaults (not overridden).
- **Loop** (`optimized_bounds.py:317-556`):
  - Each iteration computes the bound (`:350-369`).
  - `loss = sum(-lb_reduced * ~stop)` (`:402-412`). Domains that are already verified are masked out of the loss, but Adam momentum can still move them. **UNVERIFIED** whether that matters.
  - `backward` + `opt.step` (`:533-542`, skipped on the last iteration, `:329-331`).
  - **Beta projection:** `b.data = (b >= 0) * b.data` (`:544-546`), i.e., projection onto β ≥ 0 with no upper bound.
  - **Alpha projection:** `clip_alpha` clamps to `[leaky_alpha, 1]` (`AL/operators/relu.py:365-367`, called at `:552-554`).
  - `iteration=20` means 20 bound evaluations and at most 19 steps.
- **Early stop:**
  - all domains in the batch satisfy the stop criterion (`:414-415`, `:502-505`)
  - `patience > 10`, where patience resets whenever *any* batch element improves (`:449-452`, `:507-510`)
  - `time > max_time` (`:512`)
  - `decision_thresh` is passed in (`abstractor.py:405`) but only reshaped (`optimized_bounds.py:289-292`), never used. abCROWN's `pruning_in_iteration` is absent.
- **Keep-best:**
  - The best bound is updated every iteration, per batch element, as an elementwise max over the spec dimension (`:151-169`, `:434-438`).
  - The best alpha/beta (`update_best_beta`, `:201-212`) are saved only when `i<1`, `i>int(iteration*start_save_best)` (i.e. `i>10`), or on stop (`:461-497`), and restored at exit (`:561-582`).
  - As a result, the returned bound can come from iterations 1-10 while the stored alpha/beta come from a different iteration. The bound is still sound, but the warm start is then not argmax-consistent.
- **Warm start:**
  - Children inherit the parent's optimized betas: `double_betas = domain_params.betas * 2` (`abstractor.py:392`). Entries for the new split start at 0 (`SparseBeta.__init__` zeros, `AL/beta_crown.py:17-25`).
  - Children inherit the parent's alpha (`set_slope`, `abstractor.py:364-365`).
- **Intermediate bounds are frozen per subdomain.** `fix_interm_bounds=True` is set and the parent's bounds plus the split are passed as `interm_bounds` (`abstractor.py:354-358,406`). `compute_intermediate_bounds` returns early for nodes that already have current bounds (`AL/bound_general.py:851-858`). They are refined only outside the optimizer, by the MILP/GPU tighteners: `DomainsList.update_refined_bounds` (`domains_list.py:418-441`, called from `tightener/cpu_tightener.py:123` and `gpu_tightener.py:176`).
- The parent bound is passed as `reference_bounds[final_name]` (`abstractor.py:399-400`). It appears to have no effect on the final bound, because reference bounds are applied only to intermediate nodes (`AL/bound_general.py:920-925`). The child bound is therefore **not** max-ed with the parent's (static reading).

## (d) How the bound sign decides closure
- Closure test: `remaining = (output_lbs <= rhs).all(1)` (`heuristic/domains_list.py:285`; root: `:52`; initial: `verifier/verifier.py:247` via `stop_criterion_batch_any`).
- A domain is closed iff **some spec row has `lb > rhs` (strict)**. In `AL/utils.py:85-91` the docstring says ">=" but the code uses `>`.
- The threshold is `rhs`, built from the VNNLIB `(prop_mat, prop_rhs)` (`helper/spec/objective.py:31-42`). It is often 0, but not always.
- `lb` is the bound on `C·y` with `C = cs` (`batch, n_spec, n_out`). Spec rows form a conjunction describing the counterexample region, so refuting any one row closes the domain.
- The optimizer's early stop uses the same strict `>` test against `double_rhs`.

## (e) Batching and dtype
- `Verifier(batch=--batch, default 1000)` (`main.py:34`, `verifier/verifier.py:38-46`). `pick_out(self.batch)` takes domains in LIFO order (`domains_list.py:192-213`, `TensorStorage.pop`), so one `compute_bounds` call optimizes **2×batch** subdomains together.
- The batch size adapts: if GPU memory exceeds 80%, the batch is reduced (`verifier.py:474-476`).
- `crown_batch_size=Settings.backward_batch_size=inf` (`configure/advanced.py:63`). Setup fallbacks lower it to 512/128/32 (`abstractor.py:78-92`). Default device: cuda (`main.py:38`).
- dtype: `torch.set_default_dtype(torch.float32)` (`setting.py:103`); float64 only when `use_save_reasoning_step` (`:176-178`). Alpha is quantized to fp16 between iterations (see b). Beta is fp32 on CPU.

## (f) Hyperparameters and config knobs
- The beta/alpha optimizer settings are **hard-coded** in `abstractor/params.py`; there are no CLI flags or JSON keys for them.
- `Settings` is a global singleton (`setting.py:99-180`). Its fields:
  - restart/attack/MIP/early-stop: `use_restart, use_mip_tightening, use_attack, attack_interval=10, max_iterations=1e9, max_domains=1e9, skip_initial_worst_bound=-1e6`
  - split thresholds: `input_splitting_threshold=0.5, safety_num_input_perturbed=200`
  - `AdvancedSettings` (`configure/advanced.py:21-175`): restart thresholds, `mip_tightening_*`, `share_alphas=False`, `backward_batch_size=inf`, `default_abstraction_method='backward'` (used for input split)
- A JSON file can override existing `Settings` keys only: `--setting_file` (`setting.py:169-174`, examples in `example/settings/*.json`).
- CLI flags (`main.py:26-60`): `--batch --timeout --device --force_split --disable_{attack,restart,stabilize} --setting_file --export_runtime`.
- Corresponding abCROWN BaB defaults (`complete_verifier/arguments.py:416-428`): `iteration=50, lr_alpha=0.01, lr_beta=0.05, lr_decay=0.98, optimizer=adam`. **NeuralSAT uses 20 / 0.1 / 0.1 / 0.98.**

## (g) Profiler and timing hooks
- `_parallel_dpll` times each step with `tic/toc`: pick, attack, decision, **abstraction** (=`forward`, which includes the beta optimization) and add (`verifier/verifier.py:431-465`). These are logged only when `NEURALSAT_TIMING=1` (`:516-518`).
- Per-iteration loss/lr and the early-stop reason are printed when `AUTOLIRPA_DEBUG_OPT=1` (`optimized_bounds.py:499-515`).
- `verbosity>0` prints "alpha/beta optimization time" (`:593-599`), but `_init_module` forces `verbosity: 0` (`abstractor.py:124`).
- `AUTOLIRPA_PRINT_TIME` gives per-layer backward timing (`AL/backward_bound.py:154,220,261`).
- `--export_runtime` writes the total runtime only (`main.py:124`).
- `example/scripts/test_profiler.py` is a standalone `torch.profiler` example.
- There are no per-subdomain iteration counters or time-to-positive counters; these would have to be added.

## (h) Assessment
**(1) Dumping frozen per-subdomain objects: easy (about 30 LOC, one place).**
- Insertion point: `abstractor.py:_forward_hidden` between `:396` (opts set) and `:401` (`compute_bounds`). At that point everything is materialized:
  - the input box `double_input_lowers/uppers` (`:348-349`)
  - `double_cs`, `double_rhs`
  - frozen interm bounds `new_intermediate_layer_bounds` (`:354`)
  - alpha (`self.get_slope(half=False)`, after `set_slope` at `:365`; values are already fp16-rounded)
  - warm-start beta, read from `node.sparse_betas[0].{val,loc,sign,bias}` for `node in self.net.split_nodes`
  - `double_histories`
- Post-optimization values can be dumped after `:420`: `double_output_lbs`, `get_beta(num_splits)`, `get_slope(half=False)`.
- A more generic hook is `optimized_bounds.py:285` (after `set_beta`, where all parameter tensors are in hand). It would also apply to abCROWN's near-identical file.
- Reference oracle g(β) with alpha frozen (**UNVERIFIED**, needs a runtime test). Load the same ONNX into `BoundedModule`, then restore alpha and SparseBeta. Next, set `optimize_bound_args.enable_beta_crown=True` and call `compute_bounds(x, C, method='backward', reuse_alpha=True, interm_bounds=..., bound_upper=False)`. This is the same pattern as `abstractor.py:374-381`. `reuse_alpha` puts the ReLUs in the `'reuse'` stage (`AL/operators/relu.py:448`). Autograd on `sparse_betas[0].val` gives the supergradient.

**(2) Swapping the beta optimizer (e.g., projected Polyak): moderate-easy (about 50-80 LOC in `optimized_bounds.py`).**
- **Optimizer construction:** `:294-299` (add a branch on `opts['optimizer']`). Alpha and beta are already separate parameter groups (alpha `:68`, beta `AL/beta_crown.py:91-95`), so the beta group can be split into its own optimizer.
- **Step:** `:533-542`. **Projection:** `:544-546`, keep `(b>=0)*b`. **Scheduler:** `:303,556` (exclude the custom group).
- **Target:** `decision_thresh` (`= double_rhs`, per domain and spec) already arrives at `:289-292`, so a per-domain Polyak step `(rhs - g)/||∂g||²` needs no new plumbing.
- **Bound value:** the per-domain value is `ret_l` at `:371`.
- Per-domain gradient norms must be summed across layers' beta tensors along `batch_dim=0`.
- **Multi-spec caveat:** the loss is a sum over specs (`:392`), but closure needs any spec > rhs (`:400`). A target-aware rule needs a scalar choice per domain, e.g. max over specs. This is a design decision that must be recorded.
- Expose the setting via `params.py:52-67` (e.g. `'optimizer': Settings.beta_optimizer`). Add the key to `AbstractionSettings` so that `--setting_file` can set it.
- **Freezing alpha** (README primary setting):
  - Use `lr_alpha=0` in `params.py:62`. Adam with lr 0 does not move, and the stored alpha stays active because `_set_alpha` calls `opt_start`.
  - **Do not** use `enable_alpha_crown=False`. Then `opt_start` is never called, the ReLUs leave the opt stage, and the stored alphas are ignored, which changes g. This is from static reading, **UNVERIFIED** at runtime.
- **Semantics to preserve:** strict `>` closure, keep-best and its save-window quirk, the `patience` rule, the last iteration without a step, and children inheriting betas.

**Comparison with alpha-beta-CROWN.**
- NeuralSAT reuses the same beta-CROWN machinery: `SparseBeta`, `set_beta`, `beta_crown_backward_bound` (abCROWN `AL/beta_crown.py:28,130,242`), and the same Adam + ExponentialLR + `(b>=0)*b` loop (abCROWN `optimized_bounds.py:580,589,1055`). The insertion points are therefore the same lines, conceptually.
- NeuralSAT's copy is smaller: no pruner, no `pruning_in_iteration`, and no cut/constraint branches in the loop.
- Its per-subdomain plumbing is a single ~100-line method (`_forward_hidden`) instead of abCROWN's `beta_CROWN_solver.py:262 update_bounds` and the surrounding BaB code (not inspected here, **UNVERIFIED**).
- NeuralSAT drawbacks:
  - beta runs only in hidden-split mode
  - the end-to-end run includes restarts, MILP tightening (Gurobi), attacks and conflict-clause BCP, all of which affect wall-clock comparisons
  - alphas are stored as fp16
  - hyperparameters are hard-coded
