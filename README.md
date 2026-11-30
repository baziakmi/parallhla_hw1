# Parallel t-SNE (`parallhla_hw1-main`)

## 1. Prerequisites

* Install `h5py` and `numpy` for the `.mat` dataset converter (`tools/mat2tsne.py`):

  ```bash
  pip install h5py numpy
  ```

* Ensure you have a C99 compiler (`gcc` or `clang`) and `make` available. OpenCilk `clang` is optional and only needed for the `cilk` backend.

* Place your raw `.mat` files in `data/` (or pass `--src /path/to/mat/files` to the converter). Converted datasets (`k49_norm_10NN`, `com-Amazon`, and `coPapersDBLP`) require roughly 430 MB of disk space.

## 2. Convert `.mat` Data

Run `make data` to convert `.mat` files from `data/` if `W.csr` is not already generated:

```bash
make data
```

If your `.mat` files are in a different folder, pass `MAT_SRC` or call `tools/mat2tsne.py` directly:

```bash
make data MAT_SRC=/path/to/your/mat/files
# or:
python3 tools/mat2tsne.py all --src /path/to/your/mat/files
```

## 3. Build and Run Self-Tests

Build the default targets (`seq`, `omp`, `pthreads`, and `tools`):

```bash
make -j4
```

Optional OpenCilk build (only if OpenCilk `clang` is installed):

```bash
make cilk CC_cilk=/path/to/opencilk/clang
```

Run the built-in self-tests to verify the compiled binaries:

```bash
make test
make test-omp
make test-pthreads
```

## 4. Validate and Run Benchmarks

1. Validate the converted datasets against the reference outputs (writes `results/validation.md`):

   ```bash
   python3 tools/bench.py validate --datasets k49_norm_10NN,com-Amazon,coPapersDBLP --threads 4
   ```

2. Run a single backend directly on a dataset (always pass `--w-is-sqdist` for converted datasets):

   ```bash
   bin/tsne_omp --wbin data/coPapersDBLP/W.csr --y0 data/coPapersDBLP/Y0.f64 \
                --w-is-sqdist --perplexity 10 --theta 0.5 --threads 8
   ```

3. Re-run the benchmark. Only do this once the numbers in validation are right:

   ```bash
   python3 tools/bench.py all --preset full --datasets k49_norm_10NN,com-Amazon,coPapersDBLP \
       --xo-dataset k49_norm_10NN --no-synthetic --threads 1,2,4,8 --cilk-cc /path/to/opencilk/clang
   ```
