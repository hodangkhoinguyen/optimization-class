#!/usr/bin/env bash
# Install Lean (elan) under /storage, create a Mathlib project, and check BetaProofs.lean.
# User-level only: nothing in the conda env or system is touched. Needs ~6 GB on /storage.
set -euo pipefail
export ELAN_HOME=/storage/nguyenho/.elan
export PATH="$ELAN_HOME/bin:$PATH"
HERE=/storage/nguyenho/optimization/lean

if ! command -v lake >/dev/null 2>&1; then
  curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -o "$HERE/elan-init.sh"
  sh "$HERE/elan-init.sh" -y --no-modify-path --default-toolchain none
fi

cd "$HERE"
if [ ! -d proj ]; then
  lake +leanprover-community/mathlib4:lean-toolchain new proj math
fi
cd proj
lake exe cache get            # prebuilt Mathlib, avoids compiling it locally
lake env lean "$HERE/BetaProofs.lean" 2>&1 | tee "$HERE/check.log"
echo "exit=${PIPESTATUS[0]}  (log: $HERE/check.log)"
