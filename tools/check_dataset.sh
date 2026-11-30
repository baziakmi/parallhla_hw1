#!/bin/bash
# usage: tools/check_dataset.sh NAME BACKEND "THREADS" [theta]
# Runs bin/tsne_seq and bin/tsne_BACKEND on a converted dataset (data/NAME, see tools/mat2tsne.py) and requires BITWISE
# equality of beta, P, F_attr, F_rep, Z, gradient and the byte-exact tree (tsne_cmp --rtol 0 --atol 0).
N=${1:?dataset}; B=${2:?backend}; THREADS=${3:-"1 4"}; D=data/$N
meta() { python3 -c "import json;print(json.load(open('$D/meta.json'))['$1'])"; }
U=$(meta perplexity); TH=${4:-$(meta theta_run)}
ARGS="--wbin $D/W.csr --y0 $D/Y0.f64 --w-is-sqdist --perplexity $U --theta $TH"
mkdir -p out; rm -rf out/cd_ref out/cd_t
./bin/tsne_seq $ARGS --out out/cd_ref >/dev/null || exit 1
fail=0
for p in $THREADS; do
  rm -rf out/cd_t
  env CILK_NWORKERS=$p ./bin/tsne_$B $ARGS --threads $p --qt-big 4096 --out out/cd_t >/dev/null || { echo "  RUN FAILED p=$p"; fail=1; continue; }
  if ./bin/tsne_cmp out/cd_ref out/cd_t --rtol 0 --atol 0 > out/cd.log; then echo "  $N $B p=$p theta=$TH: bitwise identical to seq ($(grep -c ' ok' out/cd.log) files incl. tree.bin)";
  else echo "  $N $B p=$p: MISMATCH"; cat out/cd.log; fail=1; fi
done
rm -rf out/cd_t out/cd_ref
exit $fail
