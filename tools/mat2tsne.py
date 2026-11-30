#!/usr/bin/env python3
"""
mat2tsne.py - convert the course datasets (MATLAB v7.3 / HDF5 .mat files) to the formats read by the C tools.

Input files (in --src), for a dataset NAME:
  NAME.mat       sparse matrix A (MATLAB CSC: A/jc, A/ir, A/data) + label.   A(i,j) = SIMILARITY w_ij in (0,1]
  NAME-Y0.mat    Y0 (n x 2 initial embedding), u (perplexity), theta (Barnes-Hut theta to use for the benchmark)
  NAME-ref.mat   beta, Fattr, Frep, Z, theta (reference results; computed with the theta stored HERE, not the Y0 one)

Output (in --out/NAME/):
  W.csr          binary CSR (see io_write_csr) with  val = -ln(w)  = the SQUARED DISTANCE d^2, because the reference uses
                 p(j|i) ~ exp(-beta_i * d_ij^2) = w_ij^beta_i.  Run the C tools with --w-is-sqdist.
  Y0.f64         raw float64 [n][2]
  ref/           beta.f64  fattr.f64  frep.f64  z.f64   (same names/layout as the C exports)
  meta.json      n, nnz, perplexity, theta_run, theta_ref, degree stats

The matrices are symmetric, so CSC == CSR and no transpose is needed (checked via degree sequences; --verify-sym does the
full check). Diagonal entries, if any, are dropped. Memory use is bounded by a chunk size, not by nnz.

usage: tools/mat2tsne.py NAME [NAME ...] | all   [--src DIR] [--out DIR] [--verify-sym]
"""
import argparse, json, os, struct, sys
import numpy as np

try:
    import h5py
except ImportError:
    sys.exit("h5py is required:  pip install h5py")

NAMES = ["k49_norm_10NN", "com-Amazon", "coPapersDBLP"]
CH = 4_000_000


def rows_of(h5, name, n):
    """Return an (n,2) C-contiguous float64 array whatever the HDF5 axis order is."""
    a = h5[name][:]
    if a.shape == (2, n):
        a = a.T
    assert a.shape == (n, 2), "%s has unexpected shape %s" % (name, a.shape)
    return np.ascontiguousarray(a, dtype=np.float64)


def convert(name, src, out, verify_sym):
    od = os.path.join(out, name)
    os.makedirs(os.path.join(od, "ref"), exist_ok=True)
    with h5py.File(os.path.join(src, name + ".mat"), "r") as h:
        jc = h["A/jc"][:].astype(np.int64)
        n = len(jc) - 1
        nnz = int(jc[-1])
        ir_ds, w_ds = h["A/ir"], h["A/data"]
        assert ir_ds.shape[0] == nnz and w_ds.shape[0] == nnz
        deg = np.diff(jc)

        # --- checks on the structure (chunked) ---
        indeg = np.zeros(n, dtype=np.int64)
        ndiag = 0
        wmin, wmax = np.inf, -np.inf
        for a in range(0, nnz, CH):
            b = min(nnz, a + CH)
            ir = ir_ds[a:b].astype(np.int64)
            w = w_ds[a:b]
            indeg += np.bincount(ir, minlength=n)
            cols = np.searchsorted(jc, np.arange(a, b), side="right") - 1
            ndiag += int((ir == cols).sum())
            wmin, wmax = min(wmin, float(w.min())), max(wmax, float(w.max()))
        if wmin <= 0.0 or wmax > 1.0 + 1e-12:
            print("   WARNING: weights outside (0,1] (min %g max %g): -ln(w) is not a squared distance" % (wmin, wmax))
        symmetric = bool(np.array_equal(indeg, deg))
        if not symmetric or ndiag:
            sys.exit("%s: matrix is not symmetric (or has a diagonal): transpose/diag handling needed" % name)
        if verify_sym:
            print("   full symmetry check ...")
            ir = ir_ds[:].astype(np.int64)
            cols = np.repeat(np.arange(n, dtype=np.int64), deg)
            k1, k2 = np.sort(ir * n + cols), np.sort(cols * n + ir)
            assert np.array_equal(k1, k2), "pattern not symmetric"
            del ir, cols, k1, k2

        # --- W.csr streamed: header, row_ptr, col (int32), val = -ln(w) ---
        path = os.path.join(od, "W.csr")
        with open(path, "wb") as f:
            f.write(struct.pack("<iiq", n, n, nnz))
            f.write(jc.astype("<i8").tobytes())
            for a in range(0, nnz, CH):
                f.write(ir_ds[a:min(nnz, a + CH)].astype("<i4").tobytes())
            for a in range(0, nnz, CH):
                w = w_ds[a:min(nnz, a + CH)]
                f.write((0.0 - np.log(w)).astype("<f8").tobytes())      # 0.0 - x avoids -0.0 for w == 1

    with h5py.File(os.path.join(src, name + "-Y0.mat"), "r") as h:
        Y0 = rows_of(h, "Y0", n)
        u, th_run = float(h["u"][0]), float(h["theta"][0])
    Y0.astype("<f8").tofile(os.path.join(od, "Y0.f64"))

    with h5py.File(os.path.join(src, name + "-ref.mat"), "r") as h:
        r = os.path.join(od, "ref")
        np.asarray(h["beta"][:], dtype="<f8").reshape(-1).tofile(os.path.join(r, "beta.f64"))
        rows_of(h, "Fattr", n).astype("<f8").tofile(os.path.join(r, "fattr.f64"))
        rows_of(h, "Frep", n).astype("<f8").tofile(os.path.join(r, "frep.f64"))
        np.asarray(h["Z"][:], dtype="<f8").reshape(-1).tofile(os.path.join(r, "z.f64"))
        th_ref = float(h["theta"][0])

    meta = dict(name=name, n=n, nnz=nnz, perplexity=u, theta_run=th_run, theta_ref=th_ref, symmetric=symmetric,
                w_transform="val = -ln(w)  (squared distance; run with --w-is-sqdist)",
                weights_binary=bool(wmin == 1.0 and wmax == 1.0),
                degree=dict(min=int(deg.min()), mean=float(deg.mean()), max=int(deg.max())),
                rows_deg_le_perplexity=int((deg <= u).sum()))
    with open(os.path.join(od, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("%-15s n=%d nnz=%d  perplexity=%g  theta(run)=%g theta(ref)=%g  deg min/mean/max=%d/%.1f/%d  pattern-only=%s  rows with deg<=u: %d"
          % (name, n, nnz, u, th_run, th_ref, deg.min(), deg.mean(), deg.max(), meta["weights_binary"], meta["rows_deg_le_perplexity"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--src", default="/mnt/user-data/uploads")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
    ap.add_argument("--verify-sym", action="store_true")
    a = ap.parse_args()
    for nm in (NAMES if a.names == ["all"] else a.names):
        convert(nm, a.src, a.out, a.verify_sym)


if __name__ == "__main__":
    main()
