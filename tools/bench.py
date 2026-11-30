#!/usr/bin/env python3
"""
bench.py - benchmark driver and report generator for the Barnes-Hut t-SNE gradient step.

  build      build the variants (default gcc, ATOMICS=1 pthreads, same-compiler clang)
  gen        generate the synthetic graphs (kNN clusters, power-law degrees)
  scaling    backends x threads x graphs            -> results/scaling.csv
  sched      schedule/chunk sweep on skewed graphs  -> results/sched.csv
  crossover  BH vs direct O(n^2) over n             -> results/crossover.csv
  pthreads   mutex vs atomics, spin vs blocking     -> results/pthreads.csv
  membw      STREAM triad bandwidth per thread count-> results/membw.csv
  validate   compare every backend with the course reference (-ref.mat): beta, F_attr, F_rep, Z -> results/validation.md
  report     CSVs -> results/report.md + results/plots/*.png
  all        build, gen, validate, scaling, sched, crossover, pthreads, membw, report

Course datasets (.mat): first  tools/mat2tsne.py all  (writes data/<name>/{W.csr,Y0.f64,ref/,meta.json}), then use
  --datasets k49_norm_10NN,com-Amazon,coPapersDBLP --xo-dataset k49_norm_10NN

Typical use on the cluster node:
  tools/bench.py all --preset full --threads 1,2,4,8,16,32 \
      --graph coPapersDBLP=/data/coPapersDBLP.mtx:30 --graph k49_norm_10NN=/data/k49_norm_10NN.mtx:5 \
      --xo-graph k49_norm_10NN=/data/k49_norm_10NN.mtx:5 --wrap "numactl --interleave=all"
Sandbox / smoke test:  tools/bench.py all --preset smoke --cilk-cc /path/to/opencilk/bin/clang
"""
import argparse, csv, json, math, os, random, re, struct, subprocess, sys, time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHASES = ["bisect", "symm", "attr", "tree", "com", "walk", "grad", "direct"]
PH_NAME = {"bisect": "1a bisection", "symm": "1b symmetrize", "attr": "2 attraction", "tree": "3a tree build",
           "com": "3b centers of mass", "walk": "3c BH walk+Z", "grad": "4 gradient", "direct": "direct O(n^2)"}
BH_PHASES = PHASES[:7]
FIELDS = (["ts", "build", "graph", "variant", "backend", "threads", "n", "nnz_w", "nnz_p", "deg_min", "deg_mean", "deg_max",
           "perp", "theta", "sched", "chunk_rows", "chunk_pts", "spin", "reps"] + PHASES +
          ["bh_nodes", "bh_leaf", "levels", "unconv", "wall", "status"])
BACKENDS = ["seq", "omp", "pthreads", "cilk"]
SCHEDS = ["static", "dynamic", "guided"]


# ------------------------------------------------------------------------------------ helpers
def log(*a):
    print("[bench]", *a, flush=True)


def sh(cmd, **kw):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, **kw)


def nproc():
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def default_threads():
    m, out, p = nproc(), [], 1
    while p < m:
        out.append(p)
        p *= 2
    out.append(m)
    return sorted(set(out))


class Graph:
    def __init__(self, name, mtx, perp, y0=None, wbin=False, theta=None, sqdist=False, ref=None, meta=None):
        self.name, self.mtx, self.perp = name, mtx, perp
        self.wbin, self.theta, self.sqdist, self.ref, self.meta = wbin, theta, sqdist, ref, meta
        if y0 is None:
            cand = re.sub(r"\.mtx$", "", mtx) + "_y0.f64"
            y0 = cand if os.path.exists(cand) else None
        self.y0 = y0


def dataset_graph(datadir, name):
    """Graph from tools/mat2tsne.py output: binary CSR of d^2 = -ln(w), Y0, per-dataset perplexity and theta."""
    d = os.path.join(ROOT, datadir, name)
    p = os.path.join(d, "meta.json")
    if not os.path.exists(p):
        return None
    meta = json.load(open(p))
    return Graph(name, os.path.join(d, "W.csr"), meta["perplexity"], y0=os.path.join(d, "Y0.f64"), wbin=True,
                 theta=meta["theta_run"], sqdist=True, ref=os.path.join(d, "ref"), meta=meta)


def csr_principal_submatrix(src, dst, m):
    """First m rows/cols of a binary CSR (+ first m rows of Y0): the repulsion cost depends only on the points."""
    import numpy as np
    with open(os.path.join(src, "W.csr"), "rb") as f:
        n, _, nnz = struct.unpack("<iiq", f.read(16))
    rp = np.fromfile(os.path.join(src, "W.csr"), dtype="<i8", count=m + 1, offset=16)
    k = int(rp[m])
    col = np.fromfile(os.path.join(src, "W.csr"), dtype="<i4", count=k, offset=16 + 8 * (n + 1))
    val = np.fromfile(os.path.join(src, "W.csr"), dtype="<f8", count=k, offset=16 + 8 * (n + 1) + 4 * nnz)
    rows = np.repeat(np.arange(m), np.diff(rp))
    keep = col < m
    nrp = np.concatenate(([0], np.cumsum(np.bincount(rows[keep], minlength=m)))).astype("<i8")
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(dst, "W.csr"), "wb") as f:
        f.write(struct.pack("<iiq", m, m, int(keep.sum())))
        f.write(nrp.tobytes()); f.write(col[keep].astype("<i4").tobytes()); f.write(val[keep].astype("<f8").tobytes())
    np.fromfile(os.path.join(src, "Y0.f64"), dtype="<f8", count=2 * m).tofile(os.path.join(dst, "Y0.f64"))
    meta = json.load(open(os.path.join(src, "meta.json")))
    meta.update(n=m, nnz=int(keep.sum()))
    json.dump(meta, open(os.path.join(dst, "meta.json"), "w"))


def parse_graph_spec(s):
    name, rest = s.split("=", 1)
    perp = 5.0
    m = re.match(r"^(.*):([0-9.]+)$", rest)
    if m:
        rest, perp = m.group(1), float(m.group(2))
    return Graph(name, rest, perp)


class Bench:
    def __init__(self, a):
        self.a = a
        self.out = a.out
        os.makedirs(os.path.join(self.out, "plots"), exist_ok=True)
        self.bindirs = {"gcc": a.bindir, "clang": a.clang_bindir, "atomics": a.atomics_bindir}
        self.threads = [int(x) for x in a.threads.split(",")] if a.threads else default_threads()

    # ---- running one configuration -------------------------------------------------------------
    def binary(self, backend, build="gcc"):
        p = os.path.join(ROOT, self.bindirs[build], "tsne_" + backend)
        return p if os.path.exists(p) else None

    def run_case(self, backend, g, p, build="gcc", variant="", sched=None, chunk_rows=None, chunk_pts=None,
                 direct=False, no_bh=False, z_reducer=False, spin=None, reps=None):
        exe = self.binary(backend, build)
        if exe is None:
            return None
        a = self.a
        reps = reps or a.reps
        theta = g.theta if g.theta is not None else a.theta
        cmd = [exe, "--wbin" if g.wbin else "--w", g.mtx, "--perplexity", str(g.perp), "--threads", str(p), "--reps", str(reps),
               "--theta", str(theta), "--ystd", str(a.ystd), "--iters", str(a.bisect_iters)]
        if g.sqdist:
            cmd.append("--w-is-sqdist")
        if g.y0:
            cmd += ["--y0", g.y0]
        if sched:
            cmd += ["--sched", sched]
        if chunk_rows:
            cmd += ["--chunk-rows", str(chunk_rows)]
        if chunk_pts:
            cmd += ["--chunk-pts", str(chunk_pts)]
        if direct:
            cmd.append("--direct")
        if no_bh:
            cmd.append("--no-bh")
        if z_reducer:
            cmd.append("--z-reducer")
        if a.wrap:
            cmd = a.wrap.split() + cmd
        env = dict(os.environ)
        env["CILK_NWORKERS"] = str(p)
        if backend == "omp":
            env["OMP_NUM_THREADS"] = str(p)
            if a.bind:
                env.setdefault("OMP_PROC_BIND", "close")
                env.setdefault("OMP_PLACES", "cores")
        if spin is not None:
            env["TSNE_SPIN"] = str(spin)
        t0 = time.time()
        try:
            r = sh(cmd, env=env, timeout=a.timeout)
            out, rc = r.stdout, r.returncode
        except subprocess.TimeoutExpired:
            out, rc = "", -9
        wall = time.time() - t0
        row = {k: "" for k in FIELDS}
        row.update(ts=int(t0), build=build, graph=g.name, variant=variant, backend=backend, threads=p,
                   sched=sched or "dynamic", chunk_rows=chunk_rows or "", chunk_pts=chunk_pts or "",
                   spin="" if spin is None else spin, reps=reps, wall="%.2f" % wall, status="ok")
        m = re.search(r"deg\[min/mean/max\]=(\d+)/([\d.]+)/(\d+)", out)
        if m:
            row.update(deg_min=m.group(1), deg_mean=m.group(2), deg_max=m.group(3))
        line = next((l for l in out.splitlines() if l.startswith("CSV,")), None)
        if rc != 0 or line is None:
            row["status"] = "failed(rc=%s)" % rc
            log("   FAILED:", " ".join(cmd[:6]), "...", out.strip().splitlines()[-1:] or "")
            return row
        f = line.split(",")[1:]
        row.update(n=f[2], nnz_w=f[3], nnz_p=f[4], perp=f[5], theta=f[6])
        for i, ph in enumerate(PHASES):
            row[ph] = f[7 + i]
        row.update(bh_nodes=f[15], bh_leaf=f[16], levels=f[17], unconv=f[18])
        if "using" in out and backend == "cilk" and "cilk:" in out:
            row["status"] = "workers_clamped"
        return row

    def append(self, fname, rows):
        path = os.path.join(self.out, fname)
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            if new:
                w.writeheader()
            for r in rows:
                if r:
                    w.writerow(r)

    def fresh(self, fname):
        path = os.path.join(self.out, fname)
        if os.path.exists(path) and not self.a.append:
            os.remove(path)

    # ---- graphs --------------------------------------------------------------------------------
    def dataset_graphs(self):
        names = [x for x in (self.a.datasets or "").split(",") if x]
        return [g for g in (dataset_graph(self.a.data, n) for n in names) if g is not None]

    def synthetic_graphs(self):
        a, gs = self.a, []
        if a.no_synthetic:
            return gs
        d = os.path.join(ROOT, a.data)
        for n in a.knn_sizes:
            gs.append(Graph("knn_%d" % n, os.path.join(d, "knn_%d.mtx" % n), a.perp))
        for n in a.pl_sizes:
            gs.append(Graph("pl_%d" % n, os.path.join(d, "pl_%d.mtx" % n), a.pl_perp))
        return gs

    def user_graphs(self):
        return [parse_graph_spec(s) for s in (self.a.graph or [])]

    def all_graphs(self):
        return [g for g in self.dataset_graphs() + self.user_graphs() + self.synthetic_graphs() if os.path.exists(g.mtx)]

    def skewed_graphs(self):
        gs = [g for g in self.all_graphs() if g.name.startswith("pl_") or "coPapers" in g.name or "Amazon" in g.name]
        return gs or self.all_graphs()[:1]

    # ---- subcommands ---------------------------------------------------------------------------
    def cmd_build(self):
        a = self.a
        mk = lambda *args: sh(["make", "-C", ROOT] + list(args))
        log("building default (gcc) ...")
        r = mk("all")
        if r.returncode:
            log(r.stdout[-800:])
        if a.cilk_cc:
            log("building cilk with", a.cilk_cc)
            r = mk("cilk", "CC_cilk=" + a.cilk_cc)
            if r.returncode:
                log(r.stdout[-800:])
        log("building pthreads ATOMICS=1 into", a.atomics_bindir)
        mk("pthreads", "ATOMICS=1", "BIN=" + a.atomics_bindir, "BUILD=build_atomics")
        cc = a.clang_cc or a.cilk_cc
        if cc:
            log("building same-compiler (", cc, ") variants into", a.clang_bindir)
            for b in ["seq", "pthreads", "cilk", "omp"]:
                r = mk(b, "BIN=" + a.clang_bindir, "BUILD=build_clang", "CC_%s=%s" % (b, cc), "EXTRA_CFLAGS=-Wno-newline-eof")
                if r.returncode:
                    log("   clang build of", b, "failed (%s) - that backend is skipped in the same-compiler comparison" % ("no OpenMP runtime?" if b == "omp" else "see make output"))
        mk("tools")
        for build, d in self.bindirs.items():
            have = [b for b in BACKENDS if os.path.exists(os.path.join(ROOT, d, "tsne_" + b))]
            log("  %-8s %-12s backends: %s" % (build, d, ", ".join(have) or "-"))

    def cmd_gen(self):
        a = self.a
        gen = os.path.join(ROOT, a.bindir, "tsne_gen")
        os.makedirs(os.path.join(ROOT, a.data), exist_ok=True)
        for n in a.knn_sizes:
            pre = os.path.join(ROOT, a.data, "knn_%d" % n)
            if not os.path.exists(pre + ".mtx"):
                log("generating knn_%d (k=%d; brute-force kNN is O(n^2))" % (n, a.k))
                sh([gen, "knn", str(n), str(a.k), "1", pre])
        for n in a.pl_sizes:
            pre = os.path.join(ROOT, a.data, "pl_%d" % n)
            if not os.path.exists(pre + ".mtx"):
                log("generating pl_%d (dmin=%d)" % (n, a.pl_dmin))
                sh([gen, "powerlaw", str(n), str(a.pl_dmin), "2", pre])

    def cmd_scaling(self):
        self.fresh("scaling.csv")
        builds = ["gcc"] + (["clang"] if self.a.same_compiler else [])
        for g in self.all_graphs():
            for build in builds:
                for b in BACKENDS:
                    ps = [1] if b == "seq" else self.threads
                    for p in ps:
                        if self.binary(b, build) is None:
                            continue
                        log("scaling %-14s %-5s %-8s p=%d" % (g.name, build, b, p))
                        self.append("scaling.csv", [self.run_case(b, g, p, build=build)])

    def cmd_sched(self):
        self.fresh("sched.csv")
        pmax = max(self.threads)
        chunks = [int(c) for c in self.a.chunks.split(",")]
        for g in self.skewed_graphs():
            for b in ["omp", "pthreads", "cilk"]:
                if self.binary(b) is None:
                    continue
                for sc in SCHEDS:
                    for ch in ([chunks[0]] if sc == "static" else chunks):
                        log("sched %-12s %-8s %-8s chunk=%d p=%d" % (g.name, b, sc, ch, pmax))
                        self.append("sched.csv", [self.run_case(b, g, pmax, variant="%s/%d" % (sc, ch), sched=sc,
                                                                chunk_rows=ch, chunk_pts=ch)])

    def make_xo_graphs(self):
        """(name, Graph) per n for the crossover sweep: synthetic kNN, or principal submatrices of --xo-graph."""
        a, out = self.a, []
        d = os.path.join(ROOT, a.data)
        if a.xo_dataset:
            base = dataset_graph(a.data, a.xo_dataset)
            for n in a.xo_sizes:
                if base is None or n > base.meta["n"]:
                    continue
                dst = os.path.join(d, "%s_sub%d" % (a.xo_dataset, n))
                if not os.path.exists(os.path.join(dst, "W.csr")):
                    log("extracting %d-point principal submatrix of %s" % (n, a.xo_dataset))
                    csr_principal_submatrix(os.path.join(d, a.xo_dataset), dst, n)
                out.append((n, dataset_graph(a.data, "%s_sub%d" % (a.xo_dataset, n))))
        elif a.xo_graph:
            base = parse_graph_spec(a.xo_graph)
            full = read_mtx_header(base.mtx)[0]
            for n in a.xo_sizes:
                if n > full:
                    continue
                path = os.path.join(d, "%s_sub%d.mtx" % (base.name, n))
                if not os.path.exists(path):
                    log("extracting %d x %d principal submatrix of %s" % (n, n, base.name))
                    principal_submatrix(base.mtx, path, n)
                out.append((n, Graph("%s_sub%d" % (base.name, n), path, base.perp)))
        else:
            gen = os.path.join(ROOT, a.bindir, "tsne_gen")
            for n in a.xo_sizes:
                pre = os.path.join(d, "xo_%d" % n)
                if not os.path.exists(pre + ".mtx"):
                    sh([gen, "knn", str(n), str(a.xo_k), "3", pre])
                out.append((n, Graph("xo_%d" % n, pre + ".mtx", a.xo_perp, y0=None)))
        return out

    def cmd_crossover(self):
        self.fresh("crossover.csv")
        combos = [("seq", 1)] + [(b, p) for b in ["omp", "pthreads", "cilk"] for p in sorted({1, max(self.threads)})]
        for n, g in self.make_xo_graphs():
            for b, p in combos:
                if self.binary(b) is None:
                    continue
                log("crossover n=%-7d %-8s p=%d" % (n, b, p))
                self.append("crossover.csv", [self.run_case(b, g, p, direct=True, reps=self.a.xo_reps)])

    def cmd_pthreads(self):
        self.fresh("pthreads.csv")
        gs = self.all_graphs()[:1]
        spins = ["0", "", "2000"]
        for g in gs:
            for p in [q for q in self.threads if q > 1]:
                for build, label in (("gcc", "mutex"), ("atomics", "atomics")):
                    if self.binary("pthreads", build) is None:
                        continue
                    for sp in spins:
                        log("pthreads %-12s %-8s spin=%-5s p=%d" % (g.name, label, sp or "def", p))
                        self.append("pthreads.csv", [self.run_case("pthreads", g, p, build=build,
                                                                   variant="%s/spin=%s" % (label, sp or "default"),
                                                                   spin=int(sp) if sp else None)])

    def cmd_membw(self):
        exe = os.path.join(ROOT, self.a.bindir, "stream_triad")
        if not os.path.exists(exe):
            log("stream_triad not built (make tools)")
            return
        path = os.path.join(self.out, "membw.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["threads", "GBps"])
            for p in self.threads:
                r = sh([exe, str(p), str(self.a.stream_mib)], env=dict(os.environ, OMP_PROC_BIND="close", OMP_PLACES="cores"))
                m = re.search(r"STREAM,(\d+),([\d.]+)", r.stdout)
                if m:
                    w.writerow([m.group(1), m.group(2)])
                    log("STREAM p=%s: %s GB/s" % (m.group(1), m.group(2)))

    def cmd_validate(self):
        """Run each backend with the REFERENCE theta and compare with the course reference (-ref.mat)."""
        names = [x for x in (self.a.datasets or "").split(",") if x]
        pmax = max(self.threads)
        rows = []
        pat = re.compile(r"^\s+(beta|F_attr|F_rep \(Barnes-Hut\)|F_rep \(direct O\(n\^2\)\))\s+rel L2 = ([\d.eE+-]+)")
        zpat = re.compile(r"Z \((Barnes-Hut|direct O\(n\^2\))\)\s+ours = \S+\s+ref = \S+\s+rel err = ([\d.eE+-]+)")
        for nm in names:
            g = dataset_graph(self.a.data, nm)
            if g is None:
                continue
            th = g.meta["theta_ref"]
            for b in BACKENDS:
                exe = self.binary(b)
                if exe is None:
                    continue
                p = 1 if b == "seq" else pmax
                cmd = [exe, "--wbin", g.mtx, "--y0", g.y0, "--w-is-sqdist", "--perplexity", str(g.perp), "--theta", str(th),
                       "--threads", str(p), "--ref", g.ref] + (["--direct"] if (b == "seq" and g.meta["n"] <= 60000) else [])
                log("validate %-15s %-8s p=%d theta=%g" % (nm, b, p, th))
                r = sh(cmd, env=dict(os.environ, CILK_NWORKERS=str(p)), timeout=self.a.timeout)
                vals = {}
                for line in r.stdout.splitlines():
                    m = pat.match(line)
                    if m:
                        vals[m.group(1)] = m.group(2)
                    m = zpat.search(line)
                    if m:
                        vals["Z " + m.group(1)] = m.group(2)
                rows.append((nm, b, p, th, vals))
        keys = ["beta", "F_attr", "F_rep (Barnes-Hut)", "Z Barnes-Hut", "F_rep (direct O(n^2))", "Z direct O(n^2)"]
        keys = ["beta", "F_attr", "F_rep (Barnes-Hut)", "Z Barnes-Hut", "F_rep (direct O(n^2))", "Z direct O(n^2)"]
        md = "# Validation against the course reference\n\nRelative L2 error (Z: relative error). The reference was computed with its own theta (column theta); "
        md += "'direct' rows compare the exact O(n^2) sum with the reference, i.e. they show the reference's own Barnes-Hut approximation error.\n\n"
        md += "| dataset | backend | p | theta | beta | F_attr | F_rep (BH) | Z (BH) | F_rep (direct) | Z (direct) |\n|---|---|---|---|---|---|---|---|---|---|\n"
        for nm, b, p, th, v in rows:
            md += "| %s | %s | %d | %g | %s |\n" % (nm, b, p, th, " | ".join(v.get(k, "-") if k != "Z Barnes-Hut" else v.get("Z Barnes-Hut", "-") for k in keys))
        with open(os.path.join(self.out, "validation.md"), "w") as f:
            f.write(md)
        log("wrote", os.path.join(self.out, "validation.md"))

    def cmd_all(self):
        for c in ("build", "gen", "validate", "scaling", "sched", "crossover", "pthreads", "membw", "report"):
            getattr(self, "cmd_" + c)()

    # ---- report ---------------------------------------------------------------------------------
    def cmd_report(self):
        Report(self).write()


# ------------------------------------------------------------------------------------ mtx utilities
def read_mtx_header(path):
    with open(path) as f:
        line = f.readline()
        sym = "symmetric" in line.lower()
        pat = "pattern" in line.lower()
        while line.startswith("%"):
            line = f.readline()
        n, _, nnz = map(int, line.split()[:3])
    return n, nnz, sym, pat


def principal_submatrix(src, dst, m):
    """Entries with row,col <= m of a coordinate .mtx (streaming); keeps the symmetry/field header."""
    n, nnz, sym, pat = read_mtx_header(src)
    rows = []
    with open(src) as f, open(dst + ".tmp", "w") as o:
        banner = f.readline()
        cnt = 0
        for line in f:
            if line.startswith("%"):
                continue
            if cnt == 0:
                cnt = -1
                continue
            t = line.split()
            if int(t[0]) <= m and int(t[1]) <= m:
                rows.append(line)
        o.write(banner)
        o.write("%d %d %d\n" % (m, m, len(rows)))
        o.writelines(rows)
    os.replace(dst + ".tmp", dst)


# ------------------------------------------------------------------------------------ report
def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [r for r in csv.DictReader(f) if r["status"] in ("ok", "workers_clamped")]


def tsum(r, keys):
    return sum(num(r[k]) for k in keys)


METRICS = {"total": BH_PHASES, "iter": ["attr", "tree", "com", "walk", "grad"], "step1": ["bisect", "symm"], "bh": ["tree", "com", "walk"]}


def metric(r, m):
    return tsum(r, METRICS[m]) if m in METRICS else num(r[m])


def mdtable(head, rows):
    s = "| " + " | ".join(head) + " |\n|" + "|".join("---" for _ in head) + "|\n"
    for r in rows:
        s += "| " + " | ".join(r) + " |\n"
    return s + "\n"


def fmt(x, d=4):
    if x != x:
        return "-"
    return ("%." + str(d) + "g") % x


class Report:
    def __init__(self, bench):
        self.b = bench
        self.o = bench.out
        self.sc = load(os.path.join(self.o, "scaling.csv"))
        self.sched = load(os.path.join(self.o, "sched.csv"))
        self.xo = load(os.path.join(self.o, "crossover.csv"))
        self.pt = load(os.path.join(self.o, "pthreads.csv"))
        self.bw = {}
        p = os.path.join(self.o, "membw.csv")
        if os.path.exists(p):
            with open(p) as f:
                for r in csv.DictReader(f):
                    self.bw[int(r["threads"])] = float(r["GBps"])
        self.md = []
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            self.plt = plt
        except Exception:
            self.plt = None
            log("matplotlib not available: plots skipped")

    def idx(self, rows):
        d = {}
        for r in rows:
            k = (r["build"], r["graph"], r["variant"], r["backend"], int(r["threads"]))
            if k not in d:
                d[k] = dict(r)
            else:                                           # several runs: best (min) per phase
                for ph in PHASES:
                    if num(r[ph]) > 0 and (num(d[k][ph]) <= 0 or num(r[ph]) < num(d[k][ph])):
                        d[k][ph] = r[ph]
        return d

    def w(self, s):
        self.md.append(s)

    def bw_at(self, p):
        if not self.bw:
            return float("nan")
        q = min(self.bw, key=lambda x: abs(x - p))
        return self.bw[q]

    def write(self):
        import platform
        self.w("# Barnes-Hut t-SNE gradient step - benchmark report\n")
        self.w("Generated %s on `%s` (%d usable cores). Times are best-of-N wall-clock seconds per phase.\n" %
               (time.strftime("%Y-%m-%d %H:%M"), platform.node(), nproc()))
        if nproc() < 2:
            self.w("> **Note:** this machine exposes a single core; thread-scaling numbers below are NOT meaningful "
                   "(threads are time-sliced). Run on the target node for real scaling data.\n")
        vp = os.path.join(self.o, "validation.md")
        if os.path.exists(vp):
            self.w(open(vp).read().replace("# Validation against", "## 0. Validation against", 1))
        if self.sc:
            self.scaling_section()
        if self.sched:
            self.sched_section()
        if self.xo:
            self.crossover_section()
        if self.pt:
            self.pthreads_section()
        self.bandwidth_section()
        path = os.path.join(self.o, "report.md")
        with open(path, "w") as f:
            f.write("\n".join(self.md))
        log("wrote", path)

    # ---- scaling -------------------------------------------------------------------------------
    def scaling_section(self):
        d = self.idx(self.sc)
        builds = sorted({k[0] for k in d}, key=lambda b: ["gcc", "clang", "atomics"].index(b) if b in ("gcc", "clang", "atomics") else 9)
        graphs = sorted({k[1] for k in d})
        self.w("## 1. Thread scaling\n")
        for g in graphs:
            ex = next(r for r in self.sc if r["graph"] == g)
            self.w("### Graph `%s`  (n=%s, nnz(W)=%s, nnz(P)=%s, degree min/mean/max = %s/%s/%s, perplexity %s, theta %s)\n" %
                   (g, ex["n"], ex["nnz_w"], ex["nnz_p"], ex["deg_min"], ex["deg_mean"], ex["deg_max"], ex["perp"], ex["theta"]))
            if num(ex["deg_max"]) > 0 and num(ex["deg_mean"]) > 0:
                self.w("Degree skew max/mean = **%.0fx**; unconverged/clamped rows = %s.\n" %
                       (num(ex["deg_max"]) / num(ex["deg_mean"]), ex["unconv"]))
            for build in builds:
                be = sorted({k[3] for k in d if k[0] == build and k[1] == g}, key=BACKENDS.index)
                if not be:
                    continue
                seqt = d.get((build, g, "", "seq", 1))
                self.w("**Total pipeline (steps 1-4), build `%s`.** Speedup vs the backend's own p=1 (S1) and vs `seq` of the "
                       "same build (Sseq).\n" % build)
                rows = []
                for b in be:
                    t1 = d.get((build, g, "", b, 1))
                    for p in sorted({k[4] for k in d if k[0] == build and k[1] == g and k[3] == b}):
                        r = d[(build, g, "", b, p)]
                        t = metric(r, "total")
                        s1 = metric(t1, "total") / t if t1 and t > 0 else float("nan")
                        ss = metric(seqt, "total") / t if seqt and t > 0 else float("nan")
                        rows.append([b, str(p), fmt(t), fmt(s1, 3), fmt(s1 / p, 3), fmt(ss, 3)])
                self.w(mdtable(["backend", "p", "time [s]", "S1", "efficiency S1/p", "Sseq"], rows))
                self.phase_tables(d, build, g, be)
            self.scaling_plots(d, g, builds)

    def phase_tables(self, d, build, g, be):
        pmax = max(k[4] for k in d if k[0] == build and k[1] == g)
        if pmax <= 1:
            return
        self.w("**Per-phase scaling at p=%d** (S1 = T(1)/T(p); Karp-Flatt serial fraction e = (1/S - 1/p)/(1 - 1/p); "
               "high e or low efficiency marks the bottleneck).\n" % pmax)
        rows = []
        for b in be:
            if b == "seq":
                continue
            r1, rp = d.get((build, g, "", b, 1)), d.get((build, g, "", b, pmax))
            if not r1 or not rp:
                continue
            for ph in BH_PHASES + ["iter"]:
                t1, tp = metric(r1, ph), metric(rp, ph)
                if tp <= 0 or t1 <= 0:
                    continue
                s = t1 / tp
                e = (1 / s - 1 / pmax) / (1 - 1 / pmax)
                rows.append([b, PH_NAME.get(ph, "per-iteration (2+3a+3b+3c+4)"), fmt(t1), fmt(tp), fmt(s, 3),
                             fmt(s / pmax, 3), fmt(e, 3), "%.1f%%" % (100 * tp / metric(rp, "total"))])
        self.w(mdtable(["backend", "phase", "T(1) [s]", "T(p) [s]", "S1", "eff", "Karp-Flatt e", "share of T(p)"], rows))
        self.w("**Tree-build overhead** = (3a+3b) / (3a+3b+3c), and its share of one gradient iteration (steps 2+3+4):\n")
        rows = []
        for b in be:
            for p in sorted({1, pmax}):
                r = d.get((build, g, "", b, p))
                if r and metric(r, "bh") > 0:
                    rows.append([b, str(p), "%.1f%%" % (100 * (num(r["tree"]) + num(r["com"])) / metric(r, "bh")),
                                 "%.1f%%" % (100 * (num(r["tree"]) + num(r["com"])) / metric(r, "iter"))])
        self.w(mdtable(["backend", "p", "(3a+3b)/(3a+3b+3c)", "(3a+3b)/iteration"], rows))
        # derived throughput / bandwidth
        rows = []
        for b in be:
            for p in sorted({1, pmax}):
                r = d.get((build, g, "", b, p))
                if not r:
                    continue
                n, nnzp, ta = num(r["n"]), num(r["nnz_p"]), num(r["attr"])
                if ta > 0:
                    gbps = (nnzp * 28 + n * 40) / ta / 1e9
                    stream = self.bw_at(p)
                    rows.append([b, str(p), fmt(nnzp / ta / 1e6, 3), fmt(gbps, 3), fmt(stream, 3),
                                 fmt(100 * gbps / stream, 3) + "%" if stream == stream else "-",
                                 fmt(num(r["bh_nodes"]) / n, 3) if num(r["bh_nodes"]) > 0 else "-",
                                 fmt(num(r["walk"]) * p * 1e9 / num(r["bh_nodes"]), 3) if num(r["bh_nodes"]) > 0 else "-"])
        self.w("**Memory-bandwidth view.** Step 2 moves about 28 B per nnz(P) (col 4 + val 8 + gathered y_j 16) plus 40 B per row; "
               "'achieved' assumes every gather comes from DRAM, so it is an upper bound; compare with STREAM triad. "
               "Step 3c: nodes visited per point and thread-ns per node visit (cost per visit rises when the walk stops fitting in cache).\n")
        self.w(mdtable(["backend", "p", "Mnnz(P)/s (step 2)", "step-2 GB/s (model)", "STREAM GB/s", "% of STREAM",
                        "nodes/pt (3c)", "thread-ns / visit (3c)"], rows))

    def scaling_plots(self, d, g, builds):
        plt = self.plt
        if not plt:
            return
        build = builds[0]
        be = [b for b in BACKENDS if b != "seq" and any(k[:4] == (build, g, "", b) for k in d)]
        ps = sorted({k[4] for k in d if k[0] == build and k[1] == g})
        if not be or len(ps) < 2:
            return
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for b in be:
            xs = [p for p in ps if (build, g, "", b, p) in d]
            t1 = metric(d[(build, g, "", b, 1)], "total") if (build, g, "", b, 1) in d else None
            if t1:
                ax[0].plot(xs, [t1 / metric(d[(build, g, "", b, p)], "total") for p in xs], "o-", label=b)
                ax[1].plot(xs, [t1 / metric(d[(build, g, "", b, p)], "total") / p for p in xs], "o-", label=b)
        ax[0].plot(ps, ps, "k--", label="ideal")
        ax[0].set_xscale("log", base=2); ax[0].set_yscale("log", base=2)
        ax[0].set_title("%s: speedup (steps 1-4, vs own p=1)" % g); ax[0].set_xlabel("threads"); ax[0].legend()
        ax[1].set_ylim(0, 1.1); ax[1].set_xscale("log", base=2); ax[1].set_title("parallel efficiency"); ax[1].set_xlabel("threads")
        fig.tight_layout(); fig.savefig(os.path.join(self.o, "plots", "scaling_%s.png" % g), dpi=130); plt.close(fig)
        # per-phase speedups
        fig, axs = plt.subplots(2, 4, figsize=(15, 6.5))
        for a_, ph in zip(axs.flat, BH_PHASES + ["iter"]):
            for b in be:
                xs = [p for p in ps if (build, g, "", b, p) in d]
                if (build, g, "", b, 1) not in d:
                    continue
                t1 = metric(d[(build, g, "", b, 1)], ph)
                ys = [t1 / metric(d[(build, g, "", b, p)], ph) if metric(d[(build, g, "", b, p)], ph) > 0 else float("nan") for p in xs]
                a_.plot(xs, ys, "o-", label=b)
            a_.plot(ps, ps, "k:", lw=1)
            a_.set_xscale("log", base=2); a_.set_yscale("log", base=2)
            a_.set_title(PH_NAME.get(ph, "iteration (2+3+4)"), fontsize=9)
        axs.flat[0].legend(fontsize=8)
        fig.suptitle("%s: per-phase speedup vs own p=1" % g); fig.tight_layout()
        fig.savefig(os.path.join(self.o, "plots", "phases_%s.png" % g), dpi=130); plt.close(fig)
        # stacked breakdown
        fig, ax = plt.subplots(figsize=(10, 4.5))
        labels, bottoms = [], None
        cols = []
        for b in ["seq"] + be:
            for p in ([1] if b == "seq" else sorted({1, max(ps)})):
                if (build, g, "", b, p) in d:
                    cols.append((("%s p=%d" % (b, p)), d[(build, g, "", b, p)]))
        bottoms = [0.0] * len(cols)
        for ph in BH_PHASES:
            vals = [num(r[ph]) for _, r in cols]
            ax.bar(range(len(cols)), vals, bottom=bottoms, label=PH_NAME[ph])
            bottoms = [x + y for x, y in zip(bottoms, vals)]
        ax.set_xticks(range(len(cols))); ax.set_xticklabels([c[0] for c in cols], rotation=30, ha="right")
        ax.set_ylabel("seconds"); ax.set_title("%s: phase breakdown" % g); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(self.o, "plots", "breakdown_%s.png" % g), dpi=130); plt.close(fig)
        self.w("![scaling](plots/scaling_%s.png)\n![phases](plots/phases_%s.png)\n![breakdown](plots/breakdown_%s.png)\n" % (g, g, g))

    # ---- schedules ------------------------------------------------------------------------------
    def sched_section(self):
        self.w("## 2. Load balancing: schedule and chunk size (skewed graphs)\n")
        d = self.idx(self.sched)
        for g in sorted({k[1] for k in d}):
            self.w("### `%s`  (relative to `dynamic/%s`, lower is better; >1 means slower)\n" %
                   (g, self.b.a.chunks.split(",")[0]))
            variants = sorted({k[2] for k in d if k[1] == g})
            rows = []
            for b in ["omp", "pthreads", "cilk"]:
                ref = d.get(("gcc", g, "dynamic/" + self.b.a.chunks.split(",")[0], b, max(k[4] for k in d if k[1] == g)))
                for v in variants:
                    r = next((d[k] for k in d if k[1] == g and k[2] == v and k[3] == b), None)
                    if not r:
                        continue
                    rows.append([b, v] + [fmt(num(r[ph]) / num(ref[ph]), 3) if ref and num(ref[ph]) > 0 else "-"
                                          for ph in ("bisect", "symm", "attr", "walk")] + [fmt(metric(r, "total"))])
            self.w(mdtable(["backend", "sched/chunk", "1a", "1b", "2", "3c", "total [s]"], rows))

    # ---- crossover ------------------------------------------------------------------------------
    def crossover_section(self):
        d = self.idx(self.xo)
        self.w("## 3. Crossover: Barnes-Hut (3a+3b+3c) vs direct O(n^2) repulsion\n")
        combos = sorted({(k[3], k[4]) for k in d}, key=lambda x: (BACKENDS.index(x[0]), x[1]))
        rows, series = [], {}
        for b, p in combos:
            pts = sorted(((num(r["n"]), metric(r, "bh"), num(r["direct"])) for k, r in d.items() if k[3] == b and k[4] == p))
            series[(b, p)] = pts
            cross = None
            for (n0, bh0, d0), (n1, bh1, d1) in zip(pts, pts[1:]):
                if bh0 >= d0 and bh1 < d1 and bh0 > 0 and bh1 > 0 and d0 > 0 and d1 > 0:
                    f0, f1 = math.log(bh0 / d0), math.log(bh1 / d1)          # log(ratio) crosses 0; interpolate in log n
                    t = f0 / (f0 - f1)
                    cross = math.exp(math.log(n0) + t * (math.log(n1) - math.log(n0)))
                    break
            if cross is None and pts and pts[0][1] < pts[0][2]:
                cross = "<= %d" % pts[0][0]
            elif cross is None:
                cross = "> %d" % pts[-1][0] if pts else "-"
            elif isinstance(cross, float):
                cross = "%.0f" % cross
            rows.append([b, str(p), str(cross)])
        self.w("Interpolated crossover n (BH becomes faster than direct; theta=%s):\n" % self.b.a.theta)
        self.w(mdtable(["backend", "p", "crossover n"], rows))
        rows = []
        for (b, p), pts in series.items():
            for n, bh, dd in pts:
                rows.append([b, str(p), "%d" % n, fmt(bh), fmt(dd), fmt(dd / bh, 3) if bh > 0 else "-"])
        self.w(mdtable(["backend", "p", "n", "BH [s]", "direct [s]", "direct/BH"], rows))
        if self.plt and series:
            plt = self.plt
            fig, ax = plt.subplots(figsize=(7, 5))
            for (b, p), pts in series.items():
                if p != 1 and b != "seq" and p != max(q for _, q in series):
                    continue
                xs = [x[0] for x in pts]
                l, = ax.plot(xs, [x[1] for x in pts], "o-", label="BH %s p=%d" % (b, p))
                ax.plot(xs, [x[2] for x in pts], "s--", color=l.get_color(), alpha=.6, label="direct %s p=%d" % (b, p))
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("n"); ax.set_ylabel("seconds"); ax.legend(fontsize=7)
            ax.set_title("Repulsion: BH (3a+3b+3c) vs direct")
            fig.tight_layout(); fig.savefig(os.path.join(self.o, "plots", "crossover.png"), dpi=130); plt.close(fig)
            self.w("![crossover](plots/crossover.png)\n")

    # ---- pthreads variants ----------------------------------------------------------------------
    def pthreads_section(self):
        self.w("## 4. Pthreads runtime: mutex vs atomics dispenser, spin vs blocking barrier\n")
        d = self.idx(self.pt)
        for g in sorted({k[1] for k in d}):
            rows = []
            for k in sorted(d, key=lambda k: (k[4], k[2])):
                if k[1] != g:
                    continue
                r = d[k]
                rows.append([str(k[4]), k[2], fmt(num(r["bisect"])), fmt(num(r["attr"])), fmt(num(r["tree"])),
                             fmt(num(r["com"])), fmt(num(r["walk"])), fmt(metric(r, "total"))])
            self.w("### `%s`\n" % g)
            self.w(mdtable(["p", "dispenser/spin", "1a", "2", "3a", "3b", "3c", "total"], rows))
        self.w("Barrier-heavy phases are 3a and 3b (about 6 barriers per tree level); chunk-heavy phases are 1a, 2 and 3c.\n")

    def bandwidth_section(self):
        if not self.bw:
            return
        self.w("## 5. Attainable memory bandwidth (STREAM triad)\n")
        self.w(mdtable(["threads", "GB/s"], [[str(p), fmt(v, 4)] for p, v in sorted(self.bw.items())]))
        if self.plt and len(self.bw) > 1:
            fig, ax = self.plt.subplots(figsize=(5, 3.5))
            ax.plot(sorted(self.bw), [self.bw[p] for p in sorted(self.bw)], "o-")
            ax.set_xscale("log", base=2); ax.set_xlabel("threads"); ax.set_ylabel("GB/s"); ax.set_title("STREAM triad")
            fig.tight_layout(); fig.savefig(os.path.join(self.o, "plots", "membw.png"), dpi=130); self.plt.close(fig)
            self.w("![membw](plots/membw.png)\n")


# ------------------------------------------------------------------------------------ CLI
PRESETS = {
    "smoke": dict(knn_sizes=[1500, 3000], pl_sizes=[3000], xo_sizes=[250, 500, 1000, 2000, 4000], reps=2, xo_reps=3, chunks="16,64", stream_mib=64),
    "full": dict(knn_sizes=[50000, 200000], pl_sizes=[200000, 1000000], xo_sizes=[250, 500, 1000, 2000, 4000, 8000, 16000, 32000, 64000],
                 reps=5, xo_reps=5, chunks="16,64,256", stream_mib=512),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "gen", "validate", "scaling", "sched", "crossover", "pthreads", "membw", "report", "all"])
    ap.add_argument("--preset", choices=list(PRESETS), default="smoke")
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--data", default="data")
    ap.add_argument("--bindir", default="bin")
    ap.add_argument("--clang-bindir", default="bin_clang")
    ap.add_argument("--atomics-bindir", default="bin_atomics")
    ap.add_argument("--threads", help="comma list (default: powers of two up to #cores)")
    ap.add_argument("--reps", type=int)
    ap.add_argument("--xo-reps", type=int)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--ystd", type=float, default=1.0, help="std of the random Y0 when a graph has no y0 file")
    ap.add_argument("--bisect-iters", type=int, default=200, help="cap on bisection iterations (coPapersDBLP: A3 runs all of them)")
    ap.add_argument("--datasets", help="comma list of converted course datasets under data/ (tools/mat2tsne.py)")
    ap.add_argument("--xo-dataset", help="crossover on the first-m-points principal submatrices of this converted dataset (e.g. k49_norm_10NN)")
    ap.add_argument("--no-synthetic", action="store_true", help="skip the synthetic graphs")
    ap.add_argument("--graph", action="append", help="NAME=PATH.mtx[:PERPLEXITY]  (real graphs, repeatable)")
    ap.add_argument("--xo-graph", help="NAME=PATH.mtx[:PERP]: crossover on principal submatrices of this graph (e.g. k49_norm_10NN)")
    ap.add_argument("--knn-sizes", type=lambda s: [int(x) for x in s.split(",")])
    ap.add_argument("--pl-sizes", type=lambda s: [int(x) for x in s.split(",")])
    ap.add_argument("--xo-sizes", type=lambda s: [int(x) for x in s.split(",")])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--perp", type=float, default=5.0)
    ap.add_argument("--pl-dmin", type=int, default=6)
    ap.add_argument("--pl-perp", type=float, default=5.0)
    ap.add_argument("--xo-k", type=int, default=10)
    ap.add_argument("--xo-perp", type=float, default=5.0)
    ap.add_argument("--chunks")
    ap.add_argument("--stream-mib", type=int)
    ap.add_argument("--wrap", help='command prefix, e.g. "numactl --interleave=all"')
    ap.add_argument("--bind", action="store_true", help="OMP_PROC_BIND=close OMP_PLACES=cores for the omp backend")
    ap.add_argument("--same-compiler", action="store_true", help="also run scaling with the clang build (bin_clang)")
    ap.add_argument("--cilk-cc", help="OpenCilk clang (also used for the same-compiler build)")
    ap.add_argument("--clang-cc", help="clang for the same-compiler build (default: --cilk-cc)")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--append", action="store_true", help="append to existing CSVs instead of overwriting")
    a = ap.parse_args()
    for k, v in PRESETS[a.preset].items():
        if getattr(a, k, None) is None:
            setattr(a, k, v)
    if a.same_compiler is False and a.cmd in ("all", "build") and (a.clang_cc or a.cilk_cc):
        a.same_compiler = True
    getattr(Bench(a), "cmd_" + a.cmd)()


if __name__ == "__main__":
    main()
