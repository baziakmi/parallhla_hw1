Before running the benchmarks, ensure `h5py` and `numpy` are installed (`pip install h5py numpy`), then run `make data MAT_SRC=data` to convert the `.mat` datasets into the required binary format.
Once the data is converted, build the C backends with `make` and run the validation or benchmark scripts using `python3 tools/bench.py`.
