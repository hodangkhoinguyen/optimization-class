# Related work (literature check, 2026-11-07)

- **Source:** a web-search literature check run by a subagent. It read the full text of the main verification
  papers and the OVAL and auto_LiRPA code.
- **Status:** citations and claims below are as it reported them. Anything marked "not verified" must be checked
  before a paper cites it.

## Closest work in neural-network verification

| work | what they optimise and how | relation to us |
|---|---|---|
| Dvijotham et al., UAI 2018 ([1803.06567](https://arxiv.org/abs/1803.06567)) | Concave dual, equal to the triangle LP for ReLU (Thm 1–2); subgradient/Adam; "anytime" bounds | No target-based step |
| Bunel et al., UAI 2020 (Lagrangian decomposition, [PMLR v124](https://proceedings.mlr.press/v124/bunel20a.html)) | Supergradient (Adam) or proximal method with closed-form steps | No Polyak or bundle method |
| De Palma et al. 2021 ([2104.06718](https://arxiv.org/abs/2104.06718)) | Adam with linear decay. They tried constant and 1/t steps, which were worse | No Polyak |
| De Palma et al., Active Sets (ICLR 2021) / Sparse Dual (JMLR 2024) | Supergradient / Frank-Wolfe on a tighter relaxation | Their "cuts" tighten the relaxation (Anderson); ours are Kelley cuts on g |
| β-CROWN (Wang et al., NeurIPS 2021, [2103.06624](https://arxiv.org/abs/2103.06624)) | Adam (lr 0.1/0.05, decay 0.98) | Thm 3.2 / Cor 3.2.1: max over (α, β) = triangle LP with splits, for fixed intermediate bounds; the proof gives g(α, β) ≤ d*_LP for all α, β |
| GCP-CROWN (Zhang et al., NeurIPS 2022, [2208.05740](https://arxiv.org/abs/2208.05740)), BICCOS | Adam, 20 iterations | Their "cutting planes" are constraints added to the relaxation |
| α-CROWN (Xu et al., ICLR 2021, [2011.13824](https://arxiv.org/abs/2011.13824)) | Optimal α = LP for fixed bounds (citing Salman) | Without β they cannot detect infeasible splits (Thm 3.1); they fall back on LP feasibility checks |
| Salman et al., NeurIPS 2019 ([1902.08722](https://arxiv.org/abs/1902.08722)) | Convex relaxation barrier; CROWN and similar methods are greedy dual solutions | Does not state "optimal α = LP" as a theorem |
| Lyu et al., Fastened CROWN, AAAI 2020 ([1912.00574](https://arxiv.org/abs/1912.00574)) | Slope optimisation is "generally non-convex for more than two layers" | Consistent with our Prop. 1 / 1' (appendix not verified) |

**Early termination of bounding in BaB:**
- auto_LiRPA `stop_criterion_func` is a success stop.
- `early_stop_patience` is a no-improvement stop that does not use the target.
- OVAL "stratified bounding" uses an EMA heuristic to decide whether to pay for a tighter bound.
- OVAL `early_terminate` and Kaulen, König, Hoos (AAAI 2025) are instance-level timeout predictors.
- **No certified subdomain-level futility test was found** (moderate-high confidence).

## Classical operations-research roots (cite)

- **Target-value steps:**
  - Polyak 1969, "Minimization of unsmooth functionals". Step (f* − f)/‖g‖².
  - Held & Karp 1971.
  - Held, Wolfe & Crowder 1974, "Validation of subgradient optimization".
  - Fisher 1981, Management Science 27(1). Step λ(Z* − Z_D)/‖Ax − b‖² with the incumbent Z*. λ starts at 2 and is
    halved on stalls; warm-started from the parent with a fixed number of iterations per B&B node. This is
    essentially Polyak-with-target plus abcrown's practice, with 0 in the role of the incumbent.
- **Level methods:**
  - Lemaréchal, Nemirovskii & Nesterov 1995 (Math. Prog. 69).
  - Kiwiel 1995 (proximal level).
  - Kiwiel, Larsson & Lindberg 2007 (MOR; ballstep level control for Lagrangian relaxation).
- **Kelley-model upper bounds inside B&B:** Frangioni 2005 (Annals of OR 139).
- **Heuristic early branching:**
  - BiqMac (Rendl, Rinaldi & Wiegele 2010), an optimistic forecast; attributed via BiqBin, original not read.
  - Branch-and-price early branching.
  - Column-generation stop once ⌈LB⌉ ≥ z_RMP (Gamrath 2010).

## Novelty assessment

| part of our method | already known | likely new in verification |
|---|---|---|
| (a) Polyak step with target 0 + margin | Yes, in operations research (Polyak, Held-Karp, Fisher) | The use in NN verification only |
| (b) Level-bundle with level = threshold, exact projection onto cuts ∩ box | Standard level method | Yes. Distinguish our Kelley cuts from GCP/BICCOS/Active-Set cuts |
| (c) Certified futility stop per subdomain | Heuristic versions exist; the Kelley-model bound is textbook | Yes, as a sound subdomain-level test |
| (d) Fast closing of relaxation-infeasible subdomains | The principle is in β-CROWN App. B (infeasible ⇒ unbounded dual) | The fast mechanism |
| LP upper bound for all (α, β) | β-CROWN Cor 3.2.1 | No |
| Concavity results (Prop. 1, 1') | β-CROWN calls the objective concave in β (their Eq. 8), although the relaxation choice depends on β | Our conditions refine this |

- **The box is not a weakness.** The subagent's caveat that "a box on β ≥ 0 certifies only max over the box" does
  not apply. β ≥ 0 and α ∈ [0, 1] are the actual feasible sets of the multipliers and slopes, so max over the box
  is exactly the best bound the relaxation can give.
- **Still not checked:**
  - NeuralSAT internals;
  - the Fastened CROWN appendix;
  - the BiqMac original;
  - the Held-Karp and Lemaréchal-Nemirovskii-Nesterov original texts;
  - 2024–2026 arXiv, searched only partially.
