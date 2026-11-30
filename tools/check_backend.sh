#!/bin/sh
# usage: [EXTRA="--z-reducer"] [RTOL=1e-9] tools/check_backend.sh BACKEND "THREADS..."
# (cilk: the worker count is passed as CILK_NWORKERS; default tolerance is 0 = bitwise)
# Runs bin/tsne_seq as the reference and bin/tsne_BACKEND for every (dataset, threads, sched, qt-big),
# then requires BITWISE equality (tsne_cmp --rtol 0 --atol 0) of beta, P, f_attr, f_rep, Z, grad (+direct).
B=${1:?backend}; THREADS=${2:-"1 2 4"}; D=data/chk; mkdir -p $D out
./bin/tsne_gen knn 6000 10 1 $D/knn       >/dev/null
./bin/tsne_gen powerlaw 8000 5 2 $D/pl    >/dev/null
./bin/tsne_gen knn 3000 12 3 $D/dup 0.4   >/dev/null      # 40% duplicate points
RTOL=${RTOL:-0}; ATOL=${ATOL:-0}; EXTRA=${EXTRA:-}
fail=0; runs=0
for ds in knn pl dup; do
  ./bin/tsne_seq --w $D/$ds.mtx --y0 ${D}/${ds}_y0.f64 --perplexity 5 --direct --out out/ref_$ds >/dev/null || exit 1
  for p in $THREADS; do for sc in static dynamic guided; do for big in 64 16384; do
    env CILK_NWORKERS=$p ./bin/tsne_$B --w $D/$ds.mtx --y0 ${D}/${ds}_y0.f64 --perplexity 5 --direct --threads $p \
        --sched $sc --qt-big $big --chunk-rows 16 --chunk-pts 32 $EXTRA --out out/t_$ds >/dev/null || { echo "RUN FAILED"; fail=1; continue; }
    runs=$((runs+1))
    if ./bin/tsne_cmp out/ref_$ds out/t_$ds --rtol $RTOL --atol $ATOL >out/cmp.log; then :; else
      echo "MISMATCH ds=$ds p=$p sched=$sc big=$big"; cat out/cmp.log; fail=1; fi
  done; done; done
done
[ $fail = 0 ] && echo "ALL $runs RUNS MATCH seq (rtol=$RTOL atol=$ATOL)" || echo "FAILURES"
exit $fail
