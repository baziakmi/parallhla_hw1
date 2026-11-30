#!/usr/bin/env python3
"""Regenerates fig1.png (3 panels) from the benchmark CSVs.
usage: python3 make_fig1.py [DIR_WITH_CSVS] [OUT.png]      (needs scaling.csv and crossover.csv; matplotlib)
After re-running tools/bench.py, run this, then replace the image in the Word file (and update Table 2 / the quoted numbers)."""
import csv, os, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "fig1.png"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.linewidth": 0.6})
S = [r for r in csv.DictReader(open(os.path.join(D, "scaling.csv"))) if r["status"] == "ok"]
get = lambda g, b, p: next(r for r in S if r["graph"] == g and r["backend"] == b and int(r["threads"]) == p)
IT = ["attr", "tree", "com", "walk", "grad"]
f = lambda r, ks: sum(float(r[k]) for k in ks)
graphs = [g for g in ("k49_norm_10NN", "com-Amazon", "coPapersDBLP") if any(r["graph"] == g for r in S)]
colors = dict(zip(graphs, ["#1f77b4", "#d95f02", "#2ca02c"]))
nm = lambda g: "k49" if g.startswith("k49") else g
ps = sorted({int(r["threads"]) for r in S})
PM = 8 if 8 in ps else max(ps)                      # the p used in panel (b): set to your number of logical CPUs
fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.35), gridspec_kw={"width_ratios": [1, 1.12, 1]})
for g in graphs:
    for b, ls in (("omp", "-"), ("pthreads", "--"), ("cilk", ":")):
        if not any(r["graph"] == g and r["backend"] == b for r in S): continue
        t1 = f(get(g, b, 1), IT)
        xs = [p for p in ps if any(r["graph"] == g and r["backend"] == b and int(r["threads"]) == p for r in S)]
        ax[0].plot(xs, [t1 / f(get(g, b, p), IT) for p in xs], ls, marker="o", ms=2.8, lw=1.1, color=colors[g], label=f"{nm(g)} {b}")
ax[0].plot(ps, ps, ":", color="k", lw=0.8, label="ιδανικό"); ax[0].axvline(PM, color="grey", lw=0.7, ls="-.")
ax[0].set_xscale("log", base=2); ax[0].set_yscale("log", base=2); ax[0].set_xticks(ps); ax[0].set_xticklabels(ps)
ax[0].set_xlabel("νήματα p"); ax[0].set_ylabel("speedup (βήματα 2+3+4)"); ax[0].set_title("(α) Scaling ανά επανάληψη", fontsize=7.5); ax[0].legend(fontsize=5.4, loc="upper left", frameon=False)
ph = [("symm", "1β"), ("attr", "2"), ("tree", "3α"), ("com", "3β"), ("walk", "3γ"), ("grad", "4")]
w = 0.8 / max(1, len(graphs))
for i, g in enumerate(graphs):
    r1, rp = get(g, "omp", 1), get(g, "omp", PM)
    ax[1].bar([x + (i - (len(graphs) - 1) / 2) * w for x in range(len(ph))], [float(r1[k]) / float(rp[k]) for k, _ in ph], w, color=colors[g], label=nm(g))
ax[1].set_xticks(range(len(ph))); ax[1].set_xticklabels([l for _, l in ph]); ax[1].set_ylabel(f"S₁ = T(1)/T({PM}), OpenMP"); ax[1].set_xlabel("φάση")
ax[1].set_title(f"(β) Speedup ανά φάση, p={PM}", fontsize=7.5); ax[1].legend(fontsize=5.8, frameon=False, loc="upper left", ncol=2)
ax[1].set_ylim(0, ax[1].get_ylim()[1] * 1.25)
X = [r for r in csv.DictReader(open(os.path.join(D, "crossover.csv"))) if r["status"] == "ok" and r["backend"] == "omp"]
xp = sorted({int(r["threads"]) for r in X}); pals = ["#1f77b4", "#2ca02c", "#c0392b"]
for p, c in zip([xp[0], xp[-1]] if len(xp) > 1 else xp, ["#1f77b4", "#c0392b"]):
    rr = sorted([r for r in X if int(r["threads"]) == p], key=lambda r: int(r["n"])); n = [int(r["n"]) for r in rr]
    ax[2].plot(n, [float(r["tree"]) + float(r["com"]) + float(r["walk"]) for r in rr], "-o", ms=2.5, lw=1.1, color=c, label=f"BH p={p}")
    ax[2].plot(n, [float(r["direct"]) for r in rr], "--s", ms=2.5, lw=1.1, color=c, label=f"direct p={p}")
ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel("n (πρώτα n σημεία του k49)"); ax[2].set_ylabel("χρόνος (s)")
ax[2].set_title("(γ) Crossover BH / direct, OpenMP", fontsize=7.5); ax[2].legend(fontsize=5.8, frameon=False, loc="upper left")
for a in ax: a.tick_params(width=0.5, length=2.5); a.grid(alpha=0.25, lw=0.4)
fig.tight_layout(pad=0.4, w_pad=0.9); fig.savefig(OUT, dpi=300); print("wrote", OUT)
