#!/usr/bin/env bash
# Re-create benchmark/vnncomp/{mnist_fc,oval21,cifar2020} from pinned VNNLIB repositories.
set -euo pipefail
cd "$(dirname "$0")/vnncomp" 2>/dev/null || { mkdir -p "$(dirname "$0")/vnncomp"; cd "$(dirname "$0")/vnncomp"; }
clone() { # repo dir commit paths...
  local repo=$1 dir=$2 commit=$3; shift 3
  [ -d "$dir" ] || git clone --filter=blob:none --no-checkout https://github.com/VNNLIB/$repo.git "$dir"
  (cd "$dir" && git sparse-checkout set --no-cone "$@" && git checkout -q "$commit")
}
clone Benchmarks_fc src_fc 2de02c9a335a5ec8803675f05f8b0caa6dde6288 /mnist_fc /README.md
clone Benchmarks_conv src_conv 3812a60790e6c394cdf8e4a7bd05ccca72d5bf12 /oval21 /cifar2020 /README.md
for fam in mnist_fc oval21 cifar2020; do
  src=$(ls -d src_*/$fam); mkdir -p $fam/onnx $fam/vnnlib; cp $src/instances.csv $src/README.md $fam/
  for f in $src/onnx/*.onnx.gz; do gunzip -c "$f" > $fam/onnx/$(basename "${f%.gz}"); done
  find $src/vnnlib/v1 -name '*.vnnlib.gz' | while read f; do gunzip -c "$f" > $fam/vnnlib/$(basename "${f%.gz}"); done
done
echo "Benchmarks_fc 2de02c9a335a5ec8803675f05f8b0caa6dde6288" > SOURCES.txt
echo "Benchmarks_conv 3812a60790e6c394cdf8e4a7bd05ccca72d5bf12" >> SOURCES.txt
