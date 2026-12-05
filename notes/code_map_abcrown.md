# Code map: alpha-beta-CROWN beta-optimization path

- Upstream: `baselines/upstream/alpha-beta-CROWN` @ `b58d83ccb32469fc7ae9304fa1d33568ea76b00e`, submodule `auto_LiRPA` @ `e3930353a3589f7d10879f1e71223d1eefb57196` (reports `__version__ = 0.8.0`). Read-only; nothing was modified.
- Path prefixes: `CV/` = `complete_verifier/`, `AL/` = `auto_LiRPA/auto_LiRPA/` (the submodule package).
- Anything not confirmed by reading code or running it is marked **UNVERIFIED**.

## 0. Which auto_LiRPA gets imported
- The `abcrown26` env also has a pip-installed `auto_LiRPA 0.7.2` in site-packages. It **differs substantially** from the submodule: `diff` shows 659 changed lines in `optimized_bounds.py`, 555 in `bound_general.py` and 253 in `operators/relu.py`. 0.7.2 has no mixed precision and no `reproduce_alpha_bounds`.
- abcrown uses the **submodule**. `CV/auto_LiRPA` is a symlink to `../auto_LiRPA/auto_LiRPA`. Running `python CV/abcrown.py` puts `CV/` at `sys.path[0]`, and `CV/__init__.py:20-21` also prepends `CV/`. Verified: from cwd `CV/`, `import auto_LiRPA` resolves to the submodule (0.8.0). From any other cwd without `PYTHONPATH`, it resolves to site-packages 0.7.2.
- **Standalone adapters must set** `PYTHONPATH=baselines/upstream/alpha-beta-CROWN/auto_LiRPA`.

## (a) Function that computes the certified bound g used for closure
Call chain for the default activation-split BaB (the newer staged pipeline; the legacy `bab.py:act_split_round`/`split_domain` is used only by `multi_tree_bab`):
1. `CV/complete_verifier_func.py:133` calls `general_bab` (`CV/activation_split/bab_bootstrap.py:66`). Its loop at `:286` runs three stages:
   - `branch_and_bound_preprocess` (`CV/activation_split/stage_preprocess.py:34`): `pick_out`, the split via `build_history_and_set_bounds_static` (`CV/beta_CROWN_solver_utils.py:18`), then `update_bounds_pre` (`CV/activation_split/update_bounds_phases.py:73`).
   - `branch_and_bound_solve` (`CV/activation_split/stage_solve.py:27`) calls `update_bounds_core` (`update_bounds_phases.py:174`).
   - `branch_and_bound_postprocess` (`stage_postprocess.py:23`) calls `update_bounds_post` (`update_bounds_phases.py:510`) and then `domains.add`.
2. In `update_bounds_core`, the certified bound comes from `net.net.compute_bounds(x=(new_x,), C=c, method="CROWN-optimized", interm_bounds=..., reference_bounds=..., bound_upper=False, decision_thresh=...)` (`update_bounds_phases.py:378-389`), giving `lb = tmp_ret[0]` (`:392`).
3. `BoundedModule.compute_bounds` (`AL/bound_general.py:1190`) maps `crown-optimized` to `compute_optimized` and calls `_get_optimized_bounds(bound_side='lower')` (`AL/bound_general.py:1526-1540`). That function (`AL/optimized_bounds.py:471-1149`) loops `self.compute_bounds(..., method='backward')` (`:729-748`), which runs `_compute_bounds_main` (`AL/bound_general.py:1605`) and then `backward_general` (`AL/backward_bound.py:138`).
4. Inside `backward_general`, the beta term is injected at each split node by `beta_crown_backward_bound` (`AL/beta_crown.py:242-337`; call site `AL/backward_bound.py:288-292`, guarded by `use_beta_crown = optimize_bound_args['enable_beta_crown']` at `:163`). The ReLU relaxation is `BoundRelu._backward_relaxation`/`bound_backward` (`AL/operators/relu.py:725`, `:302`) with sign selection in `multiply_by_A_signs` (`AL/operators/clampmult.py:148`).
5. Concretization on a box: `PerturbationLpNorm.concretize_matrix` (`AL/perturbations.py:213`) calls `constraints_solving` (`AL/concretize_func.py:315`). With no constraints this is the naive case `A·x0 − |A|·eps` (`:433-447`).
6. The returned value is `best_ret[0]` (`optimized_bounds.py:1149`): the **elementwise best (max) lower bound over iterations** (see c). `update_bounds_post` then takes `ret_l = max(lb, lb_last)` with the parent's bound (`update_bounds_phases.py:618-619`, skipped if `reproduce_alpha_bounds`).
- The old monolithic `LiRPANet.update_bounds` (`CV/beta_CROWN_solver.py:262`) is marked deprecated (asserts that only allowed callers use it) but has the same logic (`:416`).

## (b) Where beta, alpha, intermediate bounds and splits live
- **Beta**
  - Class `SparseBeta` (`AL/beta_crown.py:28-107`) has `val` (requires_grad), `loc` (long), `sign` and `bias` (optional). All have shape `(batch, max_splits_in_this_layer)`, zero-padded (padding has `sign=0`, `loc=0`, so it contributes nothing).
  - It is attached to the **pre-activation split nodes** (e.g. `BoundLinear` outputs; `get_split_nodes`, `AL/beta_crown.py:109-127`) as `node.sparse_betas = [SparseBeta]`. The dict form is used only if `enable_opt_interm_bounds` is set, which BaB asserts is False (`CV/state/beta.py:96-99`).
  - Beta is **sparse/per split**: one scalar per (domain, split). It is **shared across output specs**: `val*sign` is `.expand(A.size(0), -1, -1)` over the spec dimension (`AL/beta_crown.py:306-311`). Alpha, by contrast, is per spec.
  - Between BaB iterations it is stored per domain in `d['betas'][i][layer] = tensor(n_splits)` (`CV/state/beta.py:149-180`, `BetaValues`). The domain-to-net conversion is `BetaFullData.from_domain_dict` (`:74-127`), which calls `SparseBeta(...)` and `apply_splits(d['history'])`. `attach_to_net` calls `BoundedModule.accept_beta` (`AL/beta_crown.py:237`).
- **Split history** (the beta's "loc/sign"): `d['history'][i][layer] = (loc, sign, bias, score, depth)` (`CV/domain_updater.py:230`, `:353-425`). Split masks of unstable neurons come from `relu.get_split_mask` (`AL/operators/relu.py:895`, `lower<0<upper`), used via `LiRPANet.get_mask` (`CV/beta_CROWN_solver.py:208`) and `WorkingIntermBoundsInfo.compute_unstable_mask` (`CV/state/intermediate_bounds.py:417`).
- **Alpha**
  - Stored as `BoundRelu.alpha[start_node_name]`, shape `(2, spec, batch, *shape)`, where index 0 is the lower-bound pass and 1 the upper (`AL/operators/relu.py:160`).
  - The sparse variant `(2, n_unstable_spec+1, batch, n_unstable_neurons)` is used with `alpha_lookup_idx`/`alpha_indices` (`:129-157`, `:69-104`). Sanity run: `alpha[/8][/11]` has shape `(2,1,4,5)`.
  - In BaB, only the alphas for `alpha_start_nodes = [final_name] + bab.optimized_interm` are kept (`CV/beta_CROWN_solver.py:155-157`; `AlphaValueData.from_net_part`, `CV/state/alpha.py:77-107`).
  - They are stored on the domain **in float16 by default** (`solver.alpha-crown.alpha_dtype='float16'`, `CV/arguments.py:378`; `resolve_alpha_storage_dtype`, `CV/state/alpha.py:39-58`) and cast back to the graph dtype on attach (`:166-188`).
- **Intermediate bounds**
  - Stored in `d['lower_bounds'][name]` and `d['upper_bounds'][name]`, shape `(batch, *node_shape)`, for every node in `layers_requiring_bounds` (the pre-activation nodes) plus `final_name`. For the final node the entry has shape `(batch, n_spec)` and holds the domain's last bound.
  - Transferred compactly (only unstable entries; `to_unstable_bounds`, `CV/state/intermediate_bounds.py:142`) and rebuilt by `IntermBoundsFactory.construct_interm_bounds_in_d` (`:540`).
  - On a split, the children copy the parent's bounds, and the split neuron gets `lower:=0` (active) or `upper:=0` (inactive) (`CV/domain_updater.py:338-351`; general branching points at `:292-303`).
- Other per-domain tensors: `d['thresholds']` (rhs, shape `(batch, n_spec)`), `d['cs']` (C, shape `(batch, n_spec, n_out)`), `lb`/`ub` shape `(batch, n_spec)`.

## (c) Optimization loop (`AL/optimized_bounds.py:_get_optimized_bounds`)
- **Optimizer**: `optim.Adam(parameters)` (`:580`). There are no Adam kwargs, so `betas=(0.9,0.999)`, `eps=1e-8`, `weight_decay=0`. The alternative is `'sgd'` with momentum 0.9 (`:582`).
- **Parameter groups**: `{'params': alphas, 'lr': lr_alpha, 'batch_dim': 2}` (`_set_alpha`, `:117-137`), then `{'params': betas(numel>0), 'lr': lr_beta, 'batch_dim': 0}` (`AL/beta_crown.py:159-161`), plus a cut-beta group if cuts are on (`:169-177`).
- **Scheduler**: `ExponentialLR(opt, lr_decay)` (`:589`), stepped once per iteration (`:1070`). The step-`i` learning rate is `lr·0.98^i`.
- Adam state is **created fresh for every `compute_bounds` call**. There is no momentum warm start across BaB iterations.
- **Per iteration** (`for i in range(iteration)`, `:635`):
  1. Bound evaluation.
  2. `loss = sum_b(−reduce_sum_spec(lb_b) · ¬stop_b)` (`:820`, `:852`, `:864`). Domains that already meet the stop criterion get **zero gradient**, but Adam momentum can still move them. Only `exp_avg` of zero-grad entries is zeroed, and only while speculative pruning is outstanding (`:1035-1050`).
  3. `loss.backward(); opt.step()` (`:1032`, `:1051`). The last iteration does not step (`need_grad=False`, `:702-704`). So `iteration=50` means 50 bound evaluations and at most 49 Adam steps.
- **Beta projection**: `b.data = (b >= 0) * b.data` (`:1053-1055`), i.e. clamp(min=0), applied after each step. A negative entry becomes `-0.0`, which was seen in the sanity output.
- **Alpha projection**: `BoundRelu.clip_alpha`, `clamp(alpha, leaky_alpha(=0), 1)` (`AL/operators/relu.py:490-492`, called at `:1063-1065`). `_relu_mask_alpha` also clamps to `[0,1]` and forces slope 1 or 0 for stable neurons (`relu.py:701-723`).
- **Keep-best**
  - The bounds `best_ret` are updated **every** iteration, elementwise per spec, with `torch.max` for each domain whose spec-sum improved (`_update_best_ret`, `:210-294`; `_get_idx_mask` uses strict `>`, `:178-182`).
  - The **parameters** (alphas, betas via `update_best_beta`, `:361-387`) are snapshotted only if `i<1`, or `i > int(iteration*start_save_best)` (= iteration 26 or later for 50 iterations), or the stop criterion is met for all, or `patience==early_stop_patience`, or the time limit is hit (`:926-971`, condition at `:930-937`). Each snapshot is compared with the last snapshot's bound `ret_0`.
  - At the end, the saved params are written back (`:1081-1104`).
  - So **the returned beta need not reproduce the returned bound**. Sanity run: domain 2 returned lb `-0.137830071` while re-evaluating `g(beta_returned)` gave `-0.137834210`. The flag `solver.reproduce_alpha_bounds` (`CV/arguments.py:296`) aligns the two.
- **Early stop**
  - Patience: `patience = 0 if need_update else patience+1` (`:921`), where `need_update` means *any* domain in the batch improved. The loop breaks when `patience > early_stop_patience` (`:990`), i.e. after 11 non-improving iterations.
  - Stop criterion: `stop_criterion_final = stop.all()` breaks (`:866`, `:983`). In BaB, `stop_criterion_func = stop_criterion_batch_any(thresholds)` is `(lb > thr).any(dim=1)`, with **strict `>`** (`AL/utils.py:107-113`; set at `CV/activation_split/stage_solve.py:72,95`).
  - Time limit: `max_time` (`:998`).
- **Pruning in iteration**: on by default in BaB (`bab.pruning_in_iteration=True`, ratio 0.2; `CV/arguments.py:537-543`). Once more than 20% of domains are verified, verified domains are dropped from the batch (`AL/opt_pruner.py`). Their returned bound is overwritten with `thr + 1e-4` (`epsilon_over_decision_thresh`, `:410-430`, `update_best` `:279-292`).
- **Joint alpha and beta in BaB: yes.** `default_optimize_bound_args['enable_alpha_crown']=True` (`:34`) is never turned off. `set_crown_bound_opts('beta')` (`CV/beta_CROWN_solver.py:1017-1052`) sets `lr_alpha=solver.beta-crown.lr_alpha`, and both groups go into the same Adam.
- **Intermediate bounds in BaB: fixed.**
  - `fix_interm_bounds = True` is hard-coded in the staged solver (`CV/activation_split/stage_solve.py:54`).
  - In `update_bounds_core` (`:321-333`), every layer except `alpha_start_nodes` is passed as `interm_bounds`, so it is not recomputed: the parent's bounds are used with the split neuron set to 0.
  - Layers named in `bab.optimized_interm` (default `""`) are moved to `reference_bounds` and recomputed by backward CROWN with alpha (and beta) each iteration, then intersected with the reference (`AL/bound_general.py:1116-1135`).
  - `bab.recompute_interm` only affects the legacy `act_split_round` (`CV/bab.py:386,405`).
  - The **root** alpha-CROWN (`LiRPANet.build`, `CV/beta_CROWN_solver.py:544`) recomputes **all** intermediate bounds every iteration (no `interm_bounds` given). It uses per-start-node alphas, and best intermediate bounds are kept (`optimized_bounds.py:326-358`).
- **Warm start**
  - Children inherit the parent's alphas (float16-rounded, concatenated on batch dim 2; `CV/domain_updater.py:121-126`) and the parent's betas (`d['betas']` repeated, `:134-137`).
  - The **new split's beta is 0**: `SparseBeta` starts at zeros and copies only the inherited entries (`AL/beta_crown.py:35-44`).
  - `init_alpha=False` in BaB (set by `set_crown_bound_opts('alpha')` at `:1034`, never re-enabled).
  - Config `solver.beta-crown.beta_warmup` (`CV/arguments.py:433`) is **dead**: it is never read, as a grep of the whole repo shows.

**Exact defaults (`CV/arguments.py`) as used in BaB vs root:**

| key (YAML path) | default | line | effective use |
|---|---|---|---|
| `solver.beta-crown.lr_alpha` | 0.01 | 416 | BaB alpha lr |
| `solver.beta-crown.lr_beta` | 0.05 | 419 | BaB beta lr |
| `solver.beta-crown.lr_decay` | 0.98 | 422 | BaB ExponentialLR gamma |
| `solver.beta-crown.optimizer` | `adam` | 425 | BaB |
| `solver.beta-crown.iteration` | 50 | 427 | BaB iterations/subdomain batch |
| `solver.beta-crown.beta` | True | 430 | `--no_beta` ablation |
| `solver.beta-crown.enable_opt_interm_bounds` | False | 436 | asserted False in BaB |
| `solver.alpha-crown.lr_alpha` (`--lr_init_alpha`) | 0.1 | 351 | root alpha-CROWN |
| `solver.alpha-crown.iteration` (`--init_iteration`) | 100 | 354 | root alpha-CROWN |
| `solver.alpha-crown.lr_decay` | 0.98 | 360 | root |
| `solver.alpha-crown.alpha` (`--no_alpha`) | True | 348 | root alpha on/off (not BaB) |
| `solver.alpha-crown.max_time` | 1.0 (×`bab.timeout`=360 s) | 375 | `max_time` in both phases |
| `solver.alpha-crown.alpha_dtype` | `float16` | 378 | alpha storage between BaB iters |
| `solver.early_stop_patience` | 10 | 290 | both phases |
| `solver.start_save_best` | 0.5 | 293 | both phases |
| `solver.reproduce_alpha_bounds` | False | 296 | keep-best consistency |
| `solver.batch_size` | 64 | 273 | domains picked per BaB iter |
| `bab.pruning_in_iteration` / `_ratio` | True / 0.2 | 537 / 541 | in-loop pruning |
| `bab.optimized_interm` | `""` | 551 | layers re-bounded in BaB |
| `bab.decision_thresh` | 0 | 520 | rhs default for non-vnnlib specs (`CV/specifications.py:58`) |
| `general.loss_reduction_func` | `sum` | 80 | spec reduction in loss |

The library defaults in `AL/optimized_bounds.py:33-104` (`lr_alpha=0.5`, `iteration=20`) are overridden by `set_crown_bound_opts`.

Benchmark YAMLs override some of these, e.g.:
- `exp_configs/vnncomp21/mnistfc.yaml`: `iteration: 20`, `lr_beta: 0.03`, `batch_size: 4096`.
- `vnncomp21/oval21.yaml`: `lr_beta: 0.01`, with cuts.
- `vnncomp21/cifar2020_2_255.yaml`: `lr_beta: 0.01`, `batch_size: 200`.

## (d) Sign convention and closure
- History sign: `+1` means the active split `z_j >= 0` (the child gets `lower_j := 0`). `-1` means the inactive split `z_j <= 0` (`upper_j := 0`). See `CV/domain_updater.py:334-351` (`sign = 1 - 2j`; `j=0` sets the lower bound) and `:254-274`.
- Injection at the split node: `lA[..., loc] += -(val*sign)` (`AL/beta_crown.py:326-329`). With branching points (`bias`), `lb += Σ val·sign·bias` (`:330-333`). As implemented, the bound being minimized is

  `g(β) = min_{x∈box, relaxed}  cᵀf(x) − Σ_j β_j s_j (z_j(x) − b_j)`, with `β ≥ 0`, `s_j ∈ {+1 active, −1 inactive}`, and `b_j = 0` for ReLU splits.

  This is valid because `s_j(z_j − b_j) ≥ 0` inside the subdomain. It matches the paper's `+β S z` with `S = −s`.
- Closure:
  - A domain is **dropped as verified iff `any_spec(lb > thr)`**: `mask_unverified = torch.all(lb <= thr, dim=1)` (`CV/activation_split/decision_precompute.py:466`, also `:780`; `CV/branching_domains.py:471-473`).
  - Threshold `d['thresholds']` = vnnlib rhs. Specs in one BaB run are OR-ed (any spec proving `lb > rhs` closes the domain).
  - `lb` here is the optimizer's `best_ret` (before the `max` with `lb_last`).
  - `Current (lb-rhs)` is printed as `lb - thr` of the worst domain (`stage_postprocess.py:76-83`, `CV/branching_domains.py:1037-1043`).

## (e) Batching, dtype, device
- **Batching**
  - `pick_out(batch=solver.batch_size)` domains (`CV/branching_domains.py:316`). Each is split into `2^split_depth` children (`split_depth>1` when fewer than `min_batch_size_ratio*batch_size` domains are left; `CV/activation_split/decision_precompute.py:55`). All children are bounded in one `compute_bounds` call (batch dim 0).
  - Per-domain parameters are independent, and Adam is elementwise, so this equals per-domain Adam with one shared schedule and iteration budget.
  - Patience and the stop rule are **batch-global** (any improvement resets; all must stop to break).
- **dtype**: float32 unless `general.double_fp` (`CV/arguments.py:77`; `torch.set_default_dtype(float64)` at `CV/abcrown.py:81-82`). Mixed precision for BaB bounds is off by default (`bab.mixed_precision.enable_bab_bound_mixed_precision`, `:586`). Alpha is stored in fp16 between iterations (b).
- **Device**: `general.device` default `cuda` (`:66`).
- Note: this machine reported `torch.cuda.is_available()=False` (`CUDA unknown error`), so the sanity runs used CPU.

## (f) Config/API to optimize beta only, and to dump per-subdomain state
- **No upstream config freezes alpha in BaB.** Options:
  1. `solver.beta-crown.lr_alpha: 0`. Adam with lr 0 leaves alpha exactly unchanged (verified: `alpha unchanged with lr_alpha=0: True`). Alpha gradients are still computed, which costs time.
  2. Do **not** use `optimize_bound_args['enable_alpha_crown']=False`. With it, `_set_alpha` is skipped, so `opt_start()` is never called (`AL/operators/activation_base.py:215-221`) and the ReLUs fall back to **default CROWN slopes, ignoring the stored alpha**. Verified: the bound at β=0 equals plain CROWN (`-0.2289…`), not the alpha* bound (`-0.1851…`).
  3. For pure evaluation, use `compute_bounds(method='backward', reuse_alpha=True, interm_bounds=...)` with `enable_beta_crown=True` (stored alpha is used via `opt_reuse`, `AL/bound_general.py:1664-1667`). This is what the legacy `shortcut` path does for `beta=False` (`CV/beta_CROWN_solver.py:364-370`).
  - `solver.alpha-crown.alpha` (`--no_alpha`) affects only the root.
- **Intermediate bounds**: already fixed in BaB (c). `fix_interm_bounds` is an `optimize_bound_args` key (`AL/optimized_bounds.py:54`), not a CLI flag. `bab.cut.fix_intermediate_bounds` (`CV/arguments.py:662`) is cut-only.
  - `bab.branching.enable_intermediate_bound_opt` (`:813`) is **dead** (never read).
  - `solver.beta-crown.enable_opt_interm_bounds` is asserted False (`update_bounds_phases.py:111`).
- **Dumping**: there is no upstream dump of per-subdomain alpha, beta or interm bounds. Existing outputs:
  - `general.save_output` (`:139`): root CROWN and alpha-CROWN bounds only, in `arguments.Globals['out']`.
  - `bab.branching.save_visited_domains_to` (`:829`): history and depths only.
  - `ABCROWN_VIEW_INTERM=1`: prints root interm bounds and opens pdb (`CV/beta_CROWN_solver.py:722-725`).
- **Best hook for a snapshot**: immediately before `update_bounds_phases.py:378`. At that point `interm_bounds`, `reference_bounds`, `c`, `new_x.ptb.x_L/x_U`, `decision_thresh`, `d['history']`, `net.net[n].sparse_betas` for `n` in `net.net.split_nodes`, and `relu.alpha` for `relu` in `net.net.get_enabled_opt_act()` are all set. A non-invasive option is to monkeypatch `update_bounds_core` or `BoundedModule._get_optimized_bounds` from an external driver.

## (g) Profiler and timing hooks already present
- `CV/utils.py:85` `Timer` (`start/add/print`, uses `time.time()` with **no `cuda.synchronize`**) is used as `net.timer` (`CV/beta_CROWN_solver.py:138`) and `stats.timer`.
  - Keys include `pickout`, `decision`, `set_bounds`, `solve`, `core`, `accept_alpha_beta`, `bound`, `update_bounds.compute_bounds`, `extract`, `transfer`, `finalize`, `add`, `bab_iteration`.
  - `general_bab` prints per-iteration and accumulated times.
- `_get_optimized_bounds` prints `alpha/beta optimization time:` and `best_l after optimization:` when `verbosity>0` (`:1121-1127`). It prints `Early stop at {i}th iter` and `all verified at {i}th iter` (`:983-1004`). With `verbosity>2` it prints the per-iteration loss and LRs (`:1015-1023`; `print_optimized_beta` there references stale attributes, so it might crash: **UNVERIFIED**).
- Environment variables:
  - `AUTOLIRPA_DEBUG_OPT` (per-iteration loss and lr, `:976`).
  - `AUTOLIRPA_PRUNE_CURVE` (per-iteration batch size, `:1141`).
  - `AUTOLIRPA_PRINT_TIME` (slow backward nodes, `AL/backward_bound.py:216`).
  - `AUTOLIRPA_DEBUG` (`AL/utils.py:39`).
  - `SPEC_PRUNE_DEBUG` (`AL/opt_pruner.py:203`).

## (h) Minimal adapter for g(β): frozen interm bounds and alpha, given split assignment
Implemented and run in the scratch script `beta_sanity.py` (scratchpad, not in repo). Recipe:
1. `net = BoundedModule(model, torch.zeros(1,d), device=...)`. Run one root `compute_bounds(method='CROWN-optimized')` (or load saved bounds). Then `split_nodes,_ = net.get_split_nodes()` and `interm = {n.name:[n.lower,n.upper] for n in net.layers_requiring_bounds}`. Repeat over the batch and set the split neuron to `lower=0` (active) or `upper=0` (inactive).
2. Beta: for each split node, set `sb = SparseBeta((B, K), dtype=...)`; `sb.loc[:, k] = neuron_idx`; `sb.sign[:, k] = ±1`; `sb.val = beta.view(B,K).requires_grad_()`; `node.sparse_betas = [sb]`. Alternatively use `BetaFullData.from_domain_dict(...).attach_to_net` with abcrown's `d['history']`.
3. Alpha: either load stored values with `relu.alpha[final_name] = tensor(2, spec, B, *shape)`, or initialize by one `CROWN-optimized` call with `{'enable_beta_crown': False, 'init_alpha': True, 'fix_interm_bounds': True}` and `interm_bounds=interm`.
4. Evaluate: `net.set_bound_opts({'optimize_bound_args': {'enable_beta_crown': True}})`; then `lb,_ = net.compute_bounds(x=(BoundedTensor(x0, PerturbationLpNorm(x_L=xL, x_U=xU)),), C=C, method='backward', reuse_alpha=True, interm_bounds=interm, bound_upper=False)`. Run it under `torch.enable_grad()`; `lb.sum().backward()` gives `∂g/∂β` in `sb.val.grad`. `reference_bounds` is not needed when nothing is recomputed.
5. Upstream optimizer, beta only: `CROWN-optimized` with `{'enable_beta_crown': True, 'enable_alpha_crown': True, 'lr_alpha': 0.0, 'lr_beta': 0.05, 'lr_decay': 0.98, 'iteration': 50, 'init_alpha': False, 'fix_interm_bounds': True, 'stop_criterion_func': ...}`.
- **Gradient at ties**: `ClampedMultiplication` chooses the lower-relaxation branch at `A==0` (`A >= 0` mask, `AL/operators/clampmult.py:79`), and the abs in concretization has gradient 0 at 0. Whether this always gives a valid supergradient at kinks is **UNVERIFIED**.
- **Concavity (important).** With frozen alpha and interm bounds, g is piecewise-affine in β, but **not exactly concave in general**.
  - Random search with `concavity_search_v4.py`, float64, CPU, 30 nets × 150 midpoint tests per setting:
    - 1 or 2 hidden layers: worst relative gap −2.8e-16 and −7.1e-16 (concave to roundoff).
    - **3–4 hidden layers, one split per layer: genuine violations.** With random alpha, worst relative gap −1.3e-6. With alpha from subdomain alpha-CROWN, −3.2e-5; the worst triple has `g(u)=-2.1443, g(v)=-2.3009, g(mid)=-2.2133` and an absolute gap of −1.7e-4.
  - Hypothesised mechanism (**UNVERIFIED**): the sign-dependent choice `A⁺·(αz) + A⁻·(up(z))` is concave across a sign flip only where `αz ≤ up(z)`. For layers ≥2 the final-node relaxation can range outside the `[l,u]` that was computed with *other* (per-start-node) alphas.
  - Takeaway: the README's fixed-relaxation formula is only locally valid. Restrict proofs to 1-hidden-layer nets, or validate on extracted objectives.
- **Sanity run output** (`beta_sanity.py`: 2-6-6-1 net, box `[-1,1]^2`, splits on `/input[0]` and `/input-3[0]`, all 4 sign combinations):
  - Split nodes are `/input` and `/input-3`, both `BoundLinear`.
  - `g(0)` equals the subdomain alpha-CROWN bound exactly.
  - `dg/dβ` at 0: `[-0.754,-0.754,0.166,0.166]` and `[-0.340,0.340,-0.156,0.148]`.
  - Concavity minimum gap −8.9e-16.
  - Sampled min f ≥ g(0) on the non-empty domains (`-0.168 ≥ -0.185`, `-0.094 ≥ -0.138`).
  - Beta-only Adam (`lr_alpha=0`, 50 iterations) raised domains 1 and 3 from `-0.204`/`-0.156` to `-0.069`/`-0.084`. Final β: `z1=[0,0,1.6e-4,0.086]`, `z2=[0,0.759,0,0.463]`, `sign1=[1,1,-1,-1]`, `sign2=[1,-1,1,-1]`, β shape `(4,1)` per layer.
- Commands. All runs used cwd = scratchpad (`/tmp/claude-1002/-storage-nguyenho-optimization/6af256d6-0718-4f42-8e03-42d0ec0db812/scratchpad/`), with `PYTHONPATH=/storage/nguyenho/optimization/baselines/upstream/alpha-beta-CROWN/auto_LiRPA CUDA_VISIBLE_DEVICES=""` set:
  - `python beta_sanity.py`
  - `python concavity_search_v3.py 30 random`
  - `python concavity_search_v3.py 30 opt`
  - `DEPTH=1 python concavity_search_v4.py 30 opt` (and the same with `DEPTH=2`)

  The scripts are scratch-only. Copy them into `tests/` before relying on them.
