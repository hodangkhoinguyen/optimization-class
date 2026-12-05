#!/usr/bin/env bash
# Run UNMODIFIED alpha-beta-CROWN (upstream clone, read-only) on selected VNN-COMP mnist_fc
# instances and write one log per instance plus a summary CSV.
#
# Usage:
#   ./run_stock.sh [CSV_ROW ...]        # rows are 0-based line indices of mnist_fc/instances.csv
#   DEVICE=cpu ./run_stock.sh 0 24      # force a device (default: cuda if usable, else cpu)
#
# Environment overrides (all optional):
#   ABCROWN_CLONE  upstream clone            (default: ../upstream/alpha-beta-CROWN)
#   PYTHON         interpreter               (default: abcrown26 conda env python)
#   BENCH          mnist_fc benchmark dir    (default: ../../benchmark/vnncomp/mnist_fc)
#   CONFIG         YAML config               (default: ./mnistfc_stock.yaml)
#   OUT            output dir                (default: ./results)
#   DEVICE         cuda | cpu | auto         (default: auto)
#   HARD_LIMIT     outer kill limit in s     (default: 240; abcrown's own limit is
#                                             bab.override_timeout=120 in the YAML)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLONE="${ABCROWN_CLONE:-$(cd "$HERE/../upstream/alpha-beta-CROWN" && pwd)}"
PYTHON="${PYTHON:-/home/nguyenho/miniconda3/envs/abcrown26/bin/python}"
BENCH="${BENCH:-$(cd "$HERE/../../benchmark/vnncomp/mnist_fc" && pwd)}"
CONFIG="${CONFIG:-$HERE/mnistfc_stock.yaml}"
OUT="${OUT:-$HERE/results}"
DEVICE="${DEVICE:-auto}"
HARD_LIMIT="${HARD_LIMIT:-240}"
# Default selection: 256x2 rows 0 (prop_0_0.03), 18 (prop_3_0.05), 24 (prop_9_0.05),
# 25 (prop_10_0.05), 29 (prop_14_0.05); 256x4 rows 36 (prop_6_0.03), 38 (prop_8_0.03).
ROWS=("$@")
[ ${#ROWS[@]} -eq 0 ] && ROWS=(0 18 24 25 29 36 38)

# PYTHONPATH: submodule auto_LiRPA first (shadows site-packages auto_LiRPA 0.7.2), then
# complete_verifier, then pyshim/ which only provides the `vnnlib` package that upstream
# imports unconditionally but which is missing from abcrown26 (see README.md).
export PYTHONPATH="$CLONE/auto_LiRPA:$CLONE/complete_verifier:$HERE/pyshim"
# Do not write __pycache__ into the read-only upstream clone.
export PYTHONDONTWRITEBYTECODE=1

mkdir -p "$OUT"

# Local mirror of the benchmark: per-file vnnlib symlinks so that abcrown's "<vnnlib>.compiled"
# parse caches are written here instead of into the shared benchmark directory.
WORK="$HERE/work/mnist_fc"
mkdir -p "$WORK/vnnlib"
cp -f "$BENCH/instances.csv" "$WORK/instances.csv"
ln -sfn "$BENCH/onnx" "$WORK/onnx"
for f in "$BENCH"/vnnlib/*.vnnlib; do ln -sf "$f" "$WORK/vnnlib/"; done

if [ "$DEVICE" = auto ]; then
  DEVICE=$("$PYTHON" -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")' 2>/dev/null)
fi

# Record provenance: which auto_LiRPA is imported with exactly the sys.path abcrown.py sees
# (sys.path[0] = complete_verifier, then PYTHONPATH), plus git commits and environment.
{
  echo "date: $(date -Is)"
  echo "host: $(hostname)"
  echo "device: $DEVICE"
  echo "clone: $CLONE"
  echo "clone_commit: $(git -C "$CLONE" rev-parse HEAD)"
  echo "clone_dirty: $(git -C "$CLONE" status --porcelain | wc -l) changed paths"
  echo "auto_LiRPA_submodule_commit: $(git -C "$CLONE/auto_LiRPA" rev-parse HEAD)"
  echo "config: $CONFIG"
  echo "config_sha256: $(sha256sum "$CONFIG" | cut -d' ' -f1)"
  echo "PYTHONPATH: $PYTHONPATH"
  (cd "$CLONE/complete_verifier" && "$PYTHON" - <<'EOF' 2>&1 | grep -v -i warn
import os, sys
sys.path.insert(0, os.getcwd())  # emulate `python abcrown.py` (script dir first)
import auto_LiRPA, torch, vnnlib
print("python:", sys.version.split()[0], sys.executable)
print("auto_LiRPA_file:", auto_LiRPA.__file__)
print("auto_LiRPA_realpath:", os.path.realpath(auto_LiRPA.__file__))
print("auto_LiRPA_version:", getattr(auto_LiRPA, "__version__", "?"))
print("vnnlib_file:", vnnlib.__file__)
print("torch:", torch.__version__, "cuda_build:", torch.version.cuda,
      "cuda_available:", torch.cuda.is_available(), "num_threads:", torch.get_num_threads())
try:
    import gurobipy; print("gurobipy:", ".".join(map(str, gurobipy.gurobi.version())))
except Exception as e:
    print("gurobipy: IMPORT FAILED:", repr(e))
EOF
  )
  echo "nvidia-smi:"; nvidia-smi 2>&1 | sed 's/^/  /'
} > "$OUT/provenance.txt"
cat "$OUT/provenance.txt"

mapfile -t CSV_LINES < "$WORK/instances.csv"
TIMES="$OUT/wall_times.tsv"
: > "$TIMES"
for row in "${ROWS[@]}"; do
  line="${CSV_LINES[$row]}"
  onnx=$(echo "$line" | cut -d, -f1); vnn=$(echo "$line" | cut -d, -f2)
  name="$(basename "$onnx" .onnx)__$(basename "$vnn" .vnnlib)"
  log="$OUT/$name.log"
  cmd=("$PYTHON" "$CLONE/complete_verifier/abcrown.py" --config "$CONFIG"
       --root_path "$WORK" --device "$DEVICE" --start "$row" --end "$((row + 1))"
       --results_file "$OUT/$name.out.pkl" --cex_path "$OUT/$name.cex.txt")
  echo "=== row $row: $name"
  { echo "# command: ${cmd[*]}"; echo "# cwd: $OUT"; echo "# PYTHONPATH=$PYTHONPATH"; } > "$log"
  t0=$(date +%s.%N)
  (cd "$OUT" && timeout --kill-after=30 "$HARD_LIMIT" "${cmd[@]}") >> "$log" 2>&1
  rc=$?
  t1=$(date +%s.%N)
  wall=$(echo "$t1 - $t0" | bc)
  printf '%s\t%s\t%s\t%s\n' "$row" "$name" "$wall" "$rc" >> "$TIMES"
  echo "    exit=$rc wall=${wall}s  $(grep -E '^Result:' "$log" | tail -1)"
done

"$PYTHON" "$HERE/summarize.py" "$OUT" "$DEVICE"
