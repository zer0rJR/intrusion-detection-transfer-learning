"""Summarise experiment.py results the way the thesis does: mean +/- sd over seeds, paired
comparisons on matching seeds (paired t-test and Wilcoxon), Holm correction over all comparisons
of a metric, per-family recall, and a check of the rebuilt baselines against the thesis log.

  python analyze.py --runs results/runs.csv --thesis-csv thesis/all_runs_complete.csv
Writes summary.csv, paired_tests.csv, per_family_summary.csv, thesis_check.csv and report.md
next to runs.csv.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["f1", "mcc", "pr_auc", "auc", "fpr", "rec", "prec"]
THESIS_NAMES = {"Scratch": "Scratch", "TL": "TL", "XGB": "XGB", "XGB_TL": "XGB TL"}


def holm(p):
    p = np.asarray(p, float); out = np.full_like(p, np.nan); ok = ~np.isnan(p)
    q = p[ok]; order = np.argsort(q); m = len(q); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * q[i])); adj[i] = run
    out[ok] = adj; return out


def paired(R, refs, metric):
    rows = []
    for frac, g in R.groupby("frac"):
        wide = g.pivot_table(index="seed", columns="cfg", values=metric)
        for ref in refs:
            if ref not in wide:
                continue
            for cfg in wide.columns:
                if cfg == ref:
                    continue
                d = (wide[cfg] - wide[ref]).dropna(); n = len(d)
                if n < 2:
                    continue
                t_p = stats.ttest_rel(wide.loc[d.index, cfg], wide.loc[d.index, ref]).pvalue if d.std() > 0 else 1.0
                try:
                    w_p = stats.wilcoxon(d).pvalue if n >= 5 and (d != 0).any() else np.nan
                except ValueError:
                    w_p = np.nan
                half = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                rows.append(dict(metric=metric, frac=frac, cfg=cfg, vs=ref, n_seeds=n,
                                 mean_cfg=wide.loc[d.index, cfg].mean(), mean_ref=wide.loc[d.index, ref].mean(),
                                 delta=d.mean(), ci95_low=d.mean() - half, ci95_high=d.mean() + half,
                                 wins=int((d > 0).sum()), p_ttest=t_p, p_wilcoxon=w_p))
    T = pd.DataFrame(rows)
    if len(T):
        T["p_holm"] = holm(T.p_ttest.values)                  # global Holm over all comparisons of this metric
        T["significant"] = T.p_holm < 0.05
    return T


def md_table(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) and not np.isnan(v) else
                 ("-" if isinstance(v, (float, np.floating)) else str(v)) for v in r.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs.csv")
    ap.add_argument("--families", default=None, help="per_family.csv (default: next to runs.csv)")
    ap.add_argument("--thesis-csv", default=None, help="thesis/all_runs_complete.csv")
    ap.add_argument("--refs", default="XGB,TL", help="baselines every arm is compared with")
    ap.add_argument("--metrics", default="f1,pr_auc")
    args = ap.parse_args()
    out = os.path.dirname(os.path.abspath(args.runs))
    R = pd.read_csv(args.runs).drop_duplicates(["frac", "seed", "cfg"], keep="last")
    R["frac"] = R.frac.round(6)

    # 1. summary
    S = R.groupby(["frac", "cfg"])[METRICS].agg(["mean", "std"])
    S.columns = [f"{m}_{s}" for m, s in S.columns]
    S["n_seeds"] = R.groupby(["frac", "cfg"]).seed.nunique()
    S = S.reset_index().sort_values(["frac", "f1_mean"], ascending=[True, False])
    S.to_csv(os.path.join(out, "summary.csv"), index=False)

    # 2. paired tests
    refs = [r for r in args.refs.split(",") if r]
    T = pd.concat([paired(R, refs, m) for m in args.metrics.split(",")], ignore_index=True)
    T.to_csv(os.path.join(out, "paired_tests.csv"), index=False)

    # 3. per-family recall
    fam_path = args.families or os.path.join(out, "per_family.csv")
    F = None
    if os.path.exists(fam_path):
        F = pd.read_csv(fam_path).drop_duplicates(["frac", "seed", "cfg", "family"], keep="last")
        F["frac"] = F.frac.round(6)
        F = F.groupby(["frac", "family", "cfg"]).agg(recall=("recall", "mean"), n_test=("n", "first")).reset_index()
        F.to_csv(os.path.join(out, "per_family_summary.csv"), index=False)

    # 4. rebuilt baselines vs thesis log (same seeds)
    C = None
    if args.thesis_csv and os.path.exists(args.thesis_csv):
        L = pd.read_csv(args.thesis_csv); L = L[L.exp == "B_day"]; L["frac"] = L.frac.round(6)
        rows = []
        for (frac, cfg), g in R[R.cfg.isin(THESIS_NAMES)].groupby(["frac", "cfg"]):
            lg = L[(L.frac == frac) & (L.cfg == THESIS_NAMES[cfg]) & L.seed.isin(g.seed)]
            if len(lg):
                m = g.merge(lg[["seed", "f1", "pr_auc"]], on="seed", suffixes=("", "_thesis"))
                rows.append(dict(frac=frac, cfg=cfg, n_seeds=len(m), f1_rebuilt=m.f1.mean(), f1_thesis=m.f1_thesis.mean(),
                                 f1_max_abs_diff=(m.f1 - m.f1_thesis).abs().max(),
                                 pr_auc_rebuilt=m.pr_auc.mean(), pr_auc_thesis=m.pr_auc_thesis.mean()))
        C = pd.DataFrame(rows); C.to_csv(os.path.join(out, "thesis_check.csv"), index=False)

    # 5. report
    md = ["# Exp B experiment results", "",
          f"Runs: {len(R)} | arms: {R.cfg.nunique()} | seeds: {sorted(R.seed.unique())} | fracs: {sorted(R.frac.unique())}", ""]
    for frac, g in S.groupby("frac"):
        md += [f"## Label budget {frac:.0%}: mean over seeds (sorted by F1)", "",
               md_table(g[["cfg", "n_seeds", "f1_mean", "f1_std", "mcc_mean", "pr_auc_mean", "fpr_mean", "rec_mean"]]), ""]
    if len(T):
        md += ["## Paired comparisons (Holm-corrected over all comparisons of each metric)", ""]
        for (metric, frac, ref), g in T.groupby(["metric", "frac", "vs"]):
            g = g.sort_values("delta", ascending=False)
            md += [f"### {metric}, {frac:.0%}, vs {ref}", "",
                   md_table(g[["cfg", "n_seeds", "mean_cfg", "mean_ref", "delta", "ci95_low", "ci95_high",
                               "wins", "p_ttest", "p_holm", "significant"]]), ""]
    if F is not None:
        for frac, g in F.groupby("frac"):
            w = g.pivot_table(index="cfg", columns="family", values="recall").reset_index()
            n = g.groupby("family").n_test.first()
            w.columns = ["cfg"] + [f"{c} (n={n[c]})" for c in w.columns[1:]]
            md += [f"## Per-family recall, {frac:.0%}", "", md_table(w), ""]
    if C is not None and len(C):
        md += ["## Rebuilt baselines vs thesis log (same seeds)", "", md_table(C), ""]
    with open(os.path.join(out, "report.md"), "w") as f:
        f.write("\n".join(md))

    print("\n".join(md[:2]))
    for frac, g in S.groupby("frac"):
        print(f"\n{frac:.0%}:"); print(g[["cfg", "n_seeds", "f1_mean", "f1_std", "pr_auc_mean", "fpr_mean"]]
                                       .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if len(T):
        sig = T[T.significant]
        print(f"\nSignificant after Holm: {len(sig)} of {len(T)} comparisons")
        if len(sig):
            print(sig[["metric", "frac", "cfg", "vs", "delta", "p_holm"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nWrote summary.csv, paired_tests.csv, per_family_summary.csv, thesis_check.csv, report.md in {out}")


if __name__ == "__main__":
    main()
