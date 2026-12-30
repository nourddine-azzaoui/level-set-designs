"""LaTeX tables of the paper, from the files in results/. Usage: python -m stpa.tables"""
import numpy as np
import pandas as pd

from .experiments import OUT

TAB = OUT.parent / "tables"
NAME = {"MCls": r"$\operatorname{MC}^{\mathrm{ls}}$", "GRls": r"$\operatorname{GR}^{\mathrm{ls}}$",
        "ICls": r"$\operatorname{IC}^{\mathrm{ls}}$", "MCW": r"$\operatorname{MC}^{W}$",
        "GRW": r"$\operatorname{GR}^{W}$", "ICW": r"$\operatorname{IC}^{W}$",
        "IC1": "Unweighted IC", "HYB5": "Hybrid (GR)", "HMC5": "Hybrid (MC)"}
ORDER = list(NAME)
NAME.update(JCls=r"$\operatorname{JC}^{\mathrm{ls}}$", SUR="SUR")


def read(k):
    return pd.read_csv(OUT / f"{k}.csv", dtype={"setting": str})


def save(name, rows):
    TAB.mkdir(exist_ok=True)
    (TAB / f"{name}.tex").write_text(" \\\\\n".join(rows) + " \\\\\n")
    print(f"--- {name}"); print("\n".join(rows))


def first_all(d):
    """Number of points at which all the components are detected for the first time (inf: never)."""
    d = d[d.ncomp > 0]
    f = d[d.ndet >= d.ncomp].groupby(["strategy", "func", "rep"]).n.min()
    return f.reindex(d.groupby(["strategy", "func", "rep"]).size().index).fillna(np.inf)


def paired(d, s, n, ref="ICls", col="Qarea"):
    p = d[d.n == n].pivot_table(index=["func", "rep"], columns="strategy", values=col)
    x = p[s] - p[ref]
    return x.mean(), x.std() / len(x) ** .5


def comparison():
    h = read("hybrid")
    e2 = pd.concat([read("example2"), h[h.func == "ex2"]])
    fi, rows = pd.concat([read("fields"), h[h.func != "ex2"]]), []
    a, b = first_all(e2), first_all(fi)
    for s in ORDER:
        q = lambda d, n: d[(d.strategy == s) & (d.n == n)].Qarea.median()
        k = np.sort(a[s].values)
        lo, me, hi = (np.quantile(k, p, method="inverted_cdf" if p != .5 else "median_unbiased") for p in (.25, .5, .75))
        m, se = (0, 0) if s == "ICls" else paired(fi, s, 20)
        rows.append(f"{NAME[s]} & {me:g} & {lo:g}--{hi:g} & {q(e2, 10):.3f} & {q(e2, 20):.3f} & {q(e2, 40):.3f} & "
                    f"{q(fi, 10):.3f} & {q(fi, 20):.3f} & {q(fi, 30):.3f} & "
                    + ("--" if s == "ICls" else f"${1000 * m:+.0f}\\;({1000 * se:.0f})$"))
    save("comparison", rows)


def by_setting(k, funcs, n, S, name, labels=None):
    d, rows = read(k), []
    d = d[d.n == n]
    for t in dict.fromkeys(d.setting):
        g = d[d.setting == t]
        cells = [f"{g[(g.func == f) & (g.strategy == s)].Qarea.median():.{4 if f == "ex1" else 3}f}" for f in funcs for s in S]
        rows.append(f"{(labels or {}).get(t, t)} & " + " & ".join(cells))
    save(name, rows)


def joint():
    """Criteria that use the conditional covariances (JC, SUR) against IC."""
    d = pd.concat([read(k).assign(study=k.replace("joint_ml", "covariance").replace("joint_dim", "dimension")
                                  .replace("example1", "joint").replace("example2", "joint").replace("fields", "joint"))
                   for k in ("example1", "example2", "fields", "joint", "covariance", "joint_ml", "dimension", "joint_dim")])
    d["case"] = d.func.where(~d.func.str.startswith("field"), "fields")
    cols = [("joint", "ex1", None, 20), ("joint", "ex2", None, 20), ("joint", "ex2", None, 40),
            ("joint", "fields", None, 20), ("joint", "fields", None, 30),
            ("covariance", "ex1", "ML, nu=0.7", 20), ("covariance", "ex2", "ML, nu=0.7", 20),
            ("covariance", "ex1", "ML, nu=1.5", 20), ("covariance", "ex2", "ML, nu=1.5", 20),
            ("dimension", "hart3", None, 45), ("dimension", "hart6", None, 80)]
    rows = []
    for s in ("ICls", "JCls", "SUR", "ICW", "IC1"):
        c = []
        for st, f, k, n in cols:
            g = d[(d.study == st) & (d.case == f) & (d.n == n) & (d.strategy == s)]
            g = g if k is None else g[g.setting == k]
            c.append(f"{g.Qarea.median():.{4 if f == 'ex1' else 3}f}")
        rows.append(f"{NAME[s]} & " + " & ".join(c))
    save("joint", rows)


def sizes():
    for k in ("example1", "example2"):
        d = read(k)
        for n in sorted({4, 6, 10, 20, d.n.max()} & set(d.n)):
            g = d[d.n == n]
            print(k, n, "size of L", g.nL.iloc[0], "median size of estimated L", g.nLhat.median(), "empty:", round((g.nLhat == 0).mean(), 3))


def main():
    comparison()
    lab = {"known": r"Reference values, fixed", "kappa=0.2": r"$\kappa=0.2$, fixed", "nu=1.5": r"$\nu=1.5$, fixed",
           "ML, nu=0.7": r"$\nu=0.7$, $(\sigma,\kappa)$ re-estimated", "ML, nu=1.5": r"$\nu=1.5$, $(\sigma,\kappa)$ re-estimated"}
    by_setting("covariance", ("ex1", "ex2"), 20, ("MCls", "GRls", "ICls", "ICW", "IC1"), "covariance", lab)
    by_setting("noise", ("ex2",), 30, ("GRls", "ICls", "ICW"), "noise")
    by_setting("group", ("ex2",), 20, ("GRls", "ICls", "ICW"), "group")
    by_setting("prior", ("ex2",), 20, ("GRls", "ICls", "ICW"), "prior")
    a, b = ((TAB / f"{k}.tex").read_text().replace(" \\\\\n", "\n").splitlines() for k in ("group", "prior"))
    b = [f"${x.split(' & ', 1)[0]}$ & {x.split(' & ', 1)[1]}".replace("$+0.0$", "$0$") for x in b] + [" & & & "]
    save("group_prior", [f"{x} & {y}" for x, y in zip(a, b)])
    by_setting("grid", ("ex1", "ex2"), 20, ("GRls", "ICls"), "grid")
    joint()
    sizes()


if __name__ == "__main__":
    main()
