# Lean cross-check of the paper's claims

- `BetaProofs.lean`: Lean 4 / Mathlib statements and proofs (see the header for what is and is not formalized).
- `setup_and_check.sh`: installs Lean under `/storage/nguyenho/.elan`, creates a Mathlib project in `proj/`,
  downloads prebuilt Mathlib, and checks `BetaProofs.lean`. Output goes to `check.log`.

Run: `bash /storage/nguyenho/optimization/lean/setup_and_check.sh`
