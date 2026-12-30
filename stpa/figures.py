"""All figures of the paper, from the files in results/. Usage: python -m stpa.figures"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import core as c
from . import experiments as ex
from . import functions as fn

FIG = ex.OUT.parent / "figures"
STYLE = {"MCls": ("black", "-", "s", r"$\mathrm{MC}^{\mathrm{ls}}$"), "ICls": ("#0050c8", "--", "o", r"$\mathrm{IC}^{\mathrm{ls}}$"),
         "MCW": ("#1a8a1a", "-.", "D", r"$\mathrm{MC}^{W}$"), "ICW": ("#c81e1e", ":", "^", r"$\mathrm{IC}^{W}$"),
         "GRls": ("#7a1fa2", "-", "P", r"$\mathrm{GR}^{\mathrm{ls}}$"), "GRW": ("#1aa0a0", "-.", "X", r"$\mathrm{GR}^{W}$"),
         "IC1": ("0.55", "-", "", "unweighted IC"), "HYB5": ("#c07000", "--", "v", "hybrid (GR)")}
SC = {"Qvalue": r"$Q_{\mathrm{value}}$", "Qdist": r"$Q_{\mathrm{dist}}$", "Qarea": r"$Q_{\mathrm{area}}$"}
plt.rcParams.update({"font.size": 12, "font.family": "serif", "mathtext.fontset": "cm", "axes.labelsize": 13,
                     "axes.spines.top": False, "axes.spines.right": False})
EXT = (0, 1, 0, 1)
P = c.grid(150)
sq = lambda y: np.asarray(y).reshape(150, 150)


def save(f, name):
    FIG.mkdir(exist_ok=True)
    f.savefig(FIG / f"{name}.pdf", bbox_inches="tight", dpi=200)
    f.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=110)
    plt.close(f)


def read(name):
    return pd.read_csv(ex.OUT / f"{name}.csv", dtype={"setting": str}, keep_default_na=True)


def image(a, y, vmin, vmax):
    im = a.imshow(sq(y), origin="lower", extent=EXT, cmap="jet", vmin=vmin, vmax=vmax)
    a.set_xticks([0, .5, 1]); a.set_yticks([0, .5, 1])
    return im


def surfaces():
    f, ax = plt.subplots(1, 2, figsize=(8.4, 3.6), constrained_layout=True)
    for a, k, t in zip(ax, ("ex1", "ex2"), ("(a) Example 1", "(b) Example 2")):
        y = ex.truth(k)[2]
        f.colorbar(image(a, y, y.min(), y.max()), ax=a)
        a.contour(sq(y), [c.T], extent=EXT, colors="black", linewidths=1.4)
        a.set_title(t); a.set_xlabel("$x_1$"); a.set_ylabel("$x_2$")
    save(f, "surfaces")


def maps(name, sizes, out):
    des = {d["strategy"]: d["design"] for d in json.loads((ex.OUT / f"{name}_designs.json").read_text()) if d["rep"] == 0}
    key = {"example1": "ex1", "example2": "ex2"}[name]
    fun, _, y, _, _ = ex.truth(key)
    ker, S = c.Kernel(ex.reference(key)), ["MCls", "GRls", "ICls", "MCW", "GRW", "ICW"]
    f, ax = plt.subplots(len(sizes), 6, figsize=(8.2, 1.42 * len(sizes) + .35), squeeze=False, sharex=True, sharey=True, constrained_layout=True)
    for i, n in enumerate(sizes):
        for j, s in enumerate(S):
            a, X = ax[i, j], np.array(des[s][:n])
            yh = c.posterior_mean(ker, X, fun(X), P)
            im = image(a, yh, y.min(), y.max())
            a.contour(sq(y), [c.T], extent=EXT, colors="white", linewidths=.9)
            a.contour(sq(yh), [c.T], extent=EXT, colors="black", linewidths=1.3)
            a.plot(*X.T, "o", color="black", mec="white", mew=.5, ms=3.6)
            if i == 0:
                a.set_title(STYLE[s][3])
            if j == 0:
                a.set_ylabel(f"$n={n}$")
    for a in ax.ravel():
        a.set_xticks([0, 1]); a.set_yticks([0, 1]); a.tick_params(labelsize=11, length=2)
    f.colorbar(im, ax=ax, shrink=.85 if len(sizes) == 1 else .4, pad=.01, aspect=12 if len(sizes) == 1 else 20)
    save(f, out)


def curves(a, d, col, S, band=True):
    for s in S:
        co, ls, m, lab = STYLE[s]
        q = d[d.strategy == s].groupby("n")[col].quantile([.25, .5, .75]).unstack()
        a.plot(q.index, q[.5], color=co, ls=ls, marker=m, ms=3.5, lw=1.4, markevery=max(2, len(q) // 9), label=lab)
        if band and s in ("MCls", "GRls", "ICls"):
            a.fill_between(q.index, q[.25], q[.75], color=co, alpha=.10, lw=0)
    a.set_xlabel("Design points $n$"); a.set_ylim(0)


def score_figure(name, out, S=("MCls", "GRls", "ICls", "MCW", "GRW", "ICW", "IC1")):
    d = read(name)
    f, ax = plt.subplots(1, 3, figsize=(8.6, 3.5))
    for a, (k, l) in zip(ax, SC.items()):
        curves(a, d, k, S); a.set_ylabel(l)
    f.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=11)
    f.tight_layout(rect=(0, 0, 1, .84)); save(f, out)


def detection():
    f, ax = plt.subplots(1, 3, figsize=(8.6, 3.5))
    S = ("MCls", "GRls", "ICls", "GRW", "ICW", "IC1", "HYB5")
    for a, k, t in ((ax[0], "example2", "(a) Example 2"), (ax[1], "fields", "(b) Random fields")):
        d = read(k); d = d[d.ncomp > 0].assign(frac=lambda x: x.ndet / x.ncomp)
        for s in S:
            co, ls, m, lab = STYLE[s]
            q = d[d.strategy == s].groupby("n").frac.mean()
            a.plot(q.index, q, color=co, ls=ls, marker=m, ms=3.5, lw=1.4, markevery=max(2, len(q) // 9), label=lab)
        a.set_title(t); a.set_xlabel("Design points $n$"); a.set_ylabel("Components detected"); a.set_ylim(0, 1.02)
    curves(ax[2], read("fields"), "Qarea", S, band=False); ax[2].set_title("(c) Random fields"); ax[2].set_ylabel(SC["Qarea"])
    f.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=11)
    f.tight_layout(rect=(0, 0, 1, .84)); save(f, "detection")


def weights():
    f, ax = plt.subplots(1, 2, figsize=(8.4, 3.5))
    wp = lambda m, v, e2: np.exp(-m**2 / (2 * (v + e2))) / np.sqrt(2 * np.pi * (v + e2))
    m, s = np.linspace(-.4, .4, 401), np.linspace(1e-3, 1.4, 400)
    for a, (x, mm, v) in zip(ax, ((m, m, 0 * m + .05**2), (s, 0 * s + .1, s**2))):
        a.plot(x, c.w_ls(c.T + mm, v), "-", color="#0050c8", label=r"$w^{\mathrm{ls}}_T$")
        for e2, co, ls in ((.005, "#c81e1e", "--"), (.2, "#1a8a1a", "-."), (.8, "#c07000", ":")):
            a.plot(x, wp(mm, v, e2), ls, color=co, label=rf"$w_{{\sigma_\varepsilon^2}}$, $\sigma^2_\varepsilon={e2}$")
        a.set_ylabel("Weight"); a.set_ylim(0)
    ax[0].set_xlabel(r"$\mu_x-T$, for $\sigma_x=0.05$"); ax[1].set_xlabel(r"$\sigma_x$, for $\mu_x-T=0.1$")
    ax[1].legend(frameon=False, fontsize=11); f.tight_layout(); save(f, "weights")


def nonsequential():
    des = json.loads((ex.OUT / "nonsequential_designs.json").read_text())
    y = fn.example1(P)
    f, ax = plt.subplots(1, 2, figsize=(8.4, 3.9), constrained_layout=True)
    for a, k, t in zip(ax, ("exc", "ls"), ("(a) Exceedance region", "(b) Level set")):
        im = image(a, y, y.min(), y.max())
        a.contour(sq(y), [c.T], extent=EXT, colors="black", linewidths=1.4)
        for m, co, ma in (("MC", "black", "s"), ("IC", "white", "o")):
            a.plot(*np.array(des[f"{m}{k}_10"]["star"]).T, ma, color=co, mec="0.4", ms=7, label=rf"$\mathrm{{{m}}}^{{\mathrm{{{k}}}}}$")
        a.set_title(t); a.set_xlabel("$x_1$"); a.set_ylabel("$x_2$")
        a.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2, frameon=False, fontsize=12)
    f.colorbar(im, ax=ax); save(f, "nonsequential_designs")
    d = pd.read_csv(ex.OUT / "efficiency.csv"); d = d[d.n == 10]
    M = ["Random", "Halton", "Sobol", "Maximin", "Minimax"]
    f, ax = plt.subplots(2, 2, figsize=(8.2, 6.6), sharex=True, sharey=True); ax = ax.ravel()
    for a, k in zip(ax, ("MCexc", "ICexc", "MCls", "ICls")):
        g = d[d.criterion == k]
        a.boxplot([g[g.method == m].efficiency for m in M], showfliers=False, widths=.6, medianprops=dict(color="black"),
                  patch_artist=True, boxprops=dict(facecolor="#bcd2ee"))
        a.set_xticks(range(1, 6), M, rotation=40)
        a.axhline(g[g.method == "dagger"].efficiency.iloc[0], color="#7a1fa2", lw=1.8, label=r"$d^{\dagger}$")
        a.axhline(g[g.method == "star"].efficiency.iloc[0], color="#c07000", lw=1.8, ls="--", label=r"$d^{*}$")
        a.set_title(rf"$\mathrm{{{k[:2]}}}^{{\mathrm{{{k[2:]}}}}}$"); a.set_ylim(0, 1.03)
    ax[0].set_ylabel("Efficiency factor"); ax[2].set_ylabel("Efficiency factor"); ax[0].legend(frameon=False, loc="lower left"); f.tight_layout(); save(f, "efficiency")
    d = pd.read_csv(ex.OUT / "iterations.csv")
    f, ax = plt.subplots(2, 2, figsize=(8.2, 5.8), sharex=True, sharey=True); ax = ax.ravel()
    for a, k in zip(ax, ("MCexc", "ICexc", "MCls", "ICls")):
        for st, co, ls in (("dagger", "#7a1fa2", "-"), ("random", "0.35", "--")):
            q = d[(d.criterion == k) & (d.start == st)].groupby("M").efficiency.quantile([.1, .5, .9]).unstack()
            a.plot(q.index, q[.5], ls, color=co, marker="o", ms=4, label=r"from $d^{\dagger}$" if st == "dagger" else "from a random design")
            a.fill_between(q.index, q[.1], q[.9], color=co, alpha=.15, lw=0)
        a.set_xscale("log"); a.set_title(rf"$\mathrm{{{k[:2]}}}^{{\mathrm{{{k[2:]}}}}}$")
    ax[0].set_ylabel("Efficiency factor"); ax[2].set_ylabel("Efficiency factor"); ax[2].set_xlabel("Iterations $M$"); ax[3].set_xlabel("Iterations $M$"); ax[0].legend(frameon=False, loc="lower right"); f.tight_layout(); save(f, "iterations")


def dimension():
    d = read("dimension")
    f, ax = plt.subplots(1, 2, figsize=(8.2, 4.2))
    for a, k, t in zip(ax, ("hart3", "hart6"), ("(a) dimension 3", "(b) dimension 6")):
        curves(a, d[d.func == k], "Qarea", ("MCls", "GRls", "ICls", "GRW", "ICW", "IC1", "HYB5"), band=False); a.set_title(t); a.set_ylabel(SC["Qarea"])
    f.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=11)
    f.tight_layout(rect=(0, 0, 1, .86)); save(f, "dimension")


def main():
    jobs = [("weights", weights), ("surfaces", surfaces), ("maps1", lambda: maps("example1", [8], "maps_example1")),
            ("maps2", lambda: maps("example2", [6, 10, 15, 20, 40], "maps_example2")),
            ("scores1", lambda: score_figure("example1", "scores_example1")),
            ("scores2", lambda: score_figure("example2", "scores_example2")),
            ("detection", detection), ("nonsequential", nonsequential), ("dimension", dimension)]
    for k, g in jobs:
        try:
            g(); print("done", k)
        except FileNotFoundError as e:
            print("skipped", k, "- missing", e.filename)


if __name__ == "__main__":
    main()
