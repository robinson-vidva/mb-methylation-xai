"""Are the marks that identify a subgroup still linked to gene activity, or are they labels?

Subgroup differences alone make methylation and expression correlate across all tumours. Here both
are centred within each of the 12 subtypes, so only variation between similar tumours is left.
Genes are selected on the training tumours and checked in the held-out tumours.

Outputs: results/tables/within_subtype_*.csv, results/tables/within_subtype_summary.json and
results/figures/within_subtype_*.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import fisher_exact, norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from common import FIG, GROUP_COLORS, GROUPS, PROC, SEED, TAB, load_manifest

sns.set_theme(style="white", font_scale=0.9)
DELTA = 0.2        # training delta beta that makes a promoter a subgroup mark
LINK = 0.3         # training within-subtype |rho| for a link
CONFIRM = 0.2      # same sign and at least this |rho| in the test tumours and after PC adjustment
LABEL = 0.2        # a label has its whole 95 percent interval inside +-LABEL, and no link in any one subgroup
N_PC = 5           # principal components removed from each data type in the adjusted analysis
SIZES = [5, 10, 20, 50, 100]
REPEATS = 50
STATUS_COLORS = {"linked": "#2a78d6", "unclear": "#b9b9b4", "label": "#eb6834"}
SHOW = ["OTX2", "VRK2", "IMPG2", "AIPL1", "CRX", "NRL", "RBM24", "GLI2", "RNF43",
        "RCVRN", "GNAT1", "ZNRF3", "SAG", "TBR1", "EYA1"]


def centre(a, labels):
    a = np.array(a, dtype=float)
    for k in np.unique(labels):
        m = labels == k
        a[:, m] -= a[:, m].mean(axis=1, keepdims=True)
    return a


def spearman_rows(a, b):
    a, b = rankdata(a, axis=1), rankdata(b, axis=1)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    den = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    return np.divide((a * b).sum(axis=1), den, out=np.zeros(len(a)), where=den > 0)


def top_pcs(a, n):
    a = a[np.argsort(-a.std(axis=1))[:4000]]
    return np.linalg.svd(a / a.std(axis=1, keepdims=True), full_matrices=False)[2][:n]


def deltas(m, grp):
    return np.array([m[:, grp == g].mean(axis=1) - m[:, grp != g].mean(axis=1) for g in GROUPS])


def interval(rho, dof):
    z, se = np.arctanh(np.clip(rho, -0.999, 0.999)), 1.06 / np.sqrt(dof - 3)
    h = norm.ppf(0.975) * se
    return np.tanh(z - h), np.tanh(z + h)


def classify(d, link=LINK, delta=DELTA):
    mark = d["max_delta_train"] >= delta
    linked = ((d["within_train"].abs() >= link)
              & (d["within_test"] * np.sign(d["within_train"]) >= CONFIRM)
              & (d["within_adjusted"] * np.sign(d["within_train"]) >= CONFIRM))
    label = ((d["ci_low"] > -LABEL) & (d["ci_high"] < LABEL)
             & (d["within_adjusted"].abs() < LABEL) & ~d["single_group_link"])
    return mark, pd.Series(np.select([linked, label], ["linked", "label"], "unclear"), index=d.index)


def swap_test(d, M, E, grp, tr, ext_grp):
    """Subgroup calls from linked or label promoters, matched on delta beta. Pools use training data only."""
    mark = (d["max_delta_train"] >= DELTA).values
    linked = np.where(mark & (d["within_train"].abs() >= LINK).values)[0]
    label = np.where(mark & (d["within_train"].abs() < 0.1).values)[0]
    dl = d["max_delta_train"].values
    rng, rows = np.random.default_rng(SEED), []
    for n in SIZES:
        for r in range(REPEATS):
            a, free, b = rng.choice(linked, n, replace=False), list(rng.permutation(label)), []
            for i in a:
                j = int(np.argmin(np.abs(dl[free] - dl[i])))
                b.append(free.pop(j))
            for kind, idx in [("linked", a), ("label", np.array(b))]:
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
                clf.fit(M[idx][:, tr].T, grp[tr])
                rows.append({"n_genes": n, "repeat": r, "gene_set": kind,
                             "mean_delta_beta": dl[idx].mean(),
                             "test": balanced_accuracy_score(grp[~tr], clf.predict(M[idx][:, ~tr].T)),
                             "external": balanced_accuracy_score(ext_grp, clf.predict(E[idx].T))})
    return pd.DataFrame(rows), len(linked), len(label)


def main():
    meth, expr = pd.read_parquet(PROC / "promoter_meth.parquet"), pd.read_parquet(PROC / "expr.parquet")
    ext = pd.read_parquet(PROC / "external_promoter_meth.parquet")
    lab = pd.read_csv(PROC / "labels.csv", index_col=0).loc[meth.index]
    ext_grp = pd.read_csv(PROC / "external_labels.csv", index_col=0).loc[ext.index, "group"].values
    keep_ext = np.isin(ext_grp, GROUPS)
    genes = meth.columns.intersection(expr.columns)
    M, X = meth[genes].values.T.astype(float), expr.loc[meth.index, genes].values.T.astype(float)
    E = ext.loc[:, genes].values.T.astype(float)[:, keep_ext]
    ext_grp = ext_grp[keep_ext]
    grp, sub, tr = lab["group"].values, lab["subtype"].values, (lab["split"] == "train").values
    n, k = len(lab), lab["subtype"].nunique()

    # ---- correlations per gene
    m, x = centre(M, sub), centre(X, sub)
    mtr, xtr = centre(M[:, tr], sub[tr]), centre(X[:, tr], sub[tr])
    mte, xte = centre(M[:, ~tr], sub[~tr]), centre(X[:, ~tr], sub[~tr])
    dtr = deltas(M[:, tr], grp[tr])
    d = pd.DataFrame(index=pd.Index(genes, name="gene"))
    d["marks_group"] = np.array(GROUPS)[np.abs(dtr).argmax(axis=0)]
    d["max_delta_train"] = np.abs(dtr).max(axis=0)
    d["direction"] = np.where(np.take_along_axis(dtr, np.abs(dtr).argmax(axis=0)[None], 0)[0] > 0,
                              "hypermethylated", "hypomethylated")
    d["pooled"] = spearman_rows(M, X)
    d["within_subtype"] = spearman_rows(m, x)
    d["within_train"], d["within_test"] = spearman_rows(mtr, xtr), spearman_rows(mte, xte)
    q = np.linalg.qr(np.vstack([top_pcs(m, N_PC), top_pcs(x, N_PC)]).T)[0]
    d["within_adjusted"] = spearman_rows(m - (m @ q) @ q.T, x - (x @ q) @ q.T)
    d["ci_low"], d["ci_high"] = interval(d["within_subtype"].values, n - k)
    for g in GROUPS:
        s = grp == g
        d[f"within_{g}"] = spearman_rows(m[:, s], x[:, s])
    # a link present in one subgroup only would be diluted in the combined number
    size = np.array([(grp == g).sum() - lab.loc[grp == g, "subtype"].nunique() for g in GROUPS])
    r = d[[f"within_{g}" for g in GROUPS]].values
    p = 2 * norm.sf(np.abs(np.arctanh(np.clip(r, -0.999, 0.999))) * np.sqrt(size - 3) / 1.06)
    fdr = multipletests(p.ravel(), method="fdr_bh")[1].reshape(p.shape)
    d["single_group_link"] = ((fdr < 0.05) & (np.abs(r) >= LINK)).any(axis=1)
    d["sd_meth_within"], d["sd_expr_within"] = m.std(axis=1), x.std(axis=1)
    rng, perm = np.random.default_rng(SEED), np.arange(n)
    for s in np.unique(sub):
        i = np.where(sub == s)[0]
        perm[i] = rng.permutation(i)
    d["permuted"] = spearman_rows(m, x[:, perm])
    d["subgroup_mark"], d["status"] = classify(d)
    d["expression_varies"] = d["sd_expr_within"] >= d["sd_expr_within"].median()
    marks = d[d["subgroup_mark"]]
    d.round(4).to_csv(TAB / "within_subtype_all_genes.csv")
    marks.sort_values("within_subtype").round(4).to_csv(TAB / "within_subtype_marks.csv")

    # ---- non-mark genes matched on variation in methylation and expression
    ref = d[~d["subgroup_mark"]]
    lv = lambda t: np.c_[np.log(t["sd_meth_within"]), np.log(t["sd_expr_within"])]
    ra, used, pick = lv(ref), np.zeros(len(ref), bool), []
    for v in lv(marks):
        dist = ((ra - v) ** 2).sum(axis=1)
        dist[used] = np.inf
        j = int(dist.argmin())
        used[j] = True
        pick.append(j)
    matched = ref.iloc[pick]

    # ---- the CpGs the classifier uses, tested one by one against their own gene
    B = pd.read_parquet(PROC / "beta_top.parquet").loc[lab.index]
    man = load_manifest().reindex(B.columns)
    cg = pd.DataFrame({"gene": man["UCSC_RefGene_Name"].str.split(";").str[0]}, index=B.columns)
    cg = cg[cg["gene"].isin(expr.columns)]
    bm, bx = B[cg.index].values.T, expr.loc[lab.index, cg["gene"]].values.T
    cg["pooled"], cg["within_subtype"] = spearman_rows(bm, bx), spearman_rows(centre(bm, sub), centre(bx, sub))
    top = pd.read_csv(TAB / "top_cpgs_per_group.csv")
    cg["model_top50"] = cg.index.isin(top["cpg"])
    cg.index.name = "cpg"
    cg[cg["model_top50"]].join(top.drop_duplicates("cpg").set_index("cpg")[["group", "region"]]).round(4) \
        .sort_values("within_subtype").to_csv(TAB / "within_subtype_model_cpgs.csv")
    old = pd.read_csv(TAB / "top_cpgs_with_expression_correlation.csv")
    old = d.loc[[g for g in old.loc[old["promoter_cpg"], "gene"].unique() if g in d.index]]

    # ---- summary tables
    rows = []
    for name, t in [("all genes", d), ("subgroup marks", marks), ("matched non-marks", matched),
                    ("genes under the model's top promoter CpGs", old)]:
        rows.append({"gene_set": name, "genes": len(t), "median_pooled": t["pooled"].median(),
                     "median_within": t["within_subtype"].median(),
                     "abs_pooled_ge_0.3": (t["pooled"].abs() >= LINK).mean(),
                     "abs_within_ge_0.3": (t["within_subtype"].abs() >= LINK).mean(),
                     "abs_permuted_ge_0.3": (t["permuted"].abs() >= LINK).mean(),
                     **{f"share_{s}": (t["status"] == s).mean() for s in STATUS_COLORS}})
    for name, t in [("model CpGs, top 50 per group", cg[cg["model_top50"]]),
                    ("model CpGs, all other inputs", cg[~cg["model_top50"]])]:
        rows.append({"gene_set": name, "genes": len(t), "median_pooled": t["pooled"].median(),
                     "median_within": t["within_subtype"].median(),
                     "abs_pooled_ge_0.3": (t["pooled"].abs() >= LINK).mean(),
                     "abs_within_ge_0.3": (t["within_subtype"].abs() >= LINK).mean()})
    pd.DataFrame(rows).round(3).to_csv(TAB / "within_subtype_gene_sets.csv", index=False)
    by = pd.crosstab(marks["marks_group"], marks["status"]).reindex(index=GROUPS, columns=list(STATUS_COLORS),
                                                                   fill_value=0)
    by.to_csv(TAB / "within_subtype_by_group.csv")
    grid = []
    for dl in (0.15, 0.2, 0.25, 0.3):
        for lk in (0.2, 0.25, 0.3, 0.35, 0.4):
            mk, st = classify(d, lk, dl)
            c = st[mk].value_counts(normalize=True)
            grid.append({"delta_beta": dl, "link_threshold": lk, "marks": int(mk.sum()),
                         "share_linked": c.get("linked", 0), "share_label": c.get("label", 0)})
    pd.DataFrame(grid).round(3).to_csv(TAB / "within_subtype_sensitivity.csv", index=False)

    swap, n_linked, n_label = swap_test(d, M, E, grp, tr, ext_grp)
    swap.round(4).to_csv(TAB / "within_subtype_swap_runs.csv", index=False)
    sw = swap.groupby(["n_genes", "gene_set"])[["mean_delta_beta", "test", "external"]].agg(["mean", "std"])
    sw.columns = ["_".join(c) for c in sw.columns]
    sw.round(3).to_csv(TAB / "within_subtype_swap_summary.csv")

    cand = marks[marks["within_train"].abs() >= LINK]
    looks = marks[marks["pooled"].abs() >= LINK]
    c = marks["status"].value_counts()
    conc = pd.read_csv(TAB / "concordant_genes_per_group.csv")
    conc = conc.merge(d["status"], left_on="gene", right_index=True)
    pd.crosstab(conc["group"], conc["status"]).reindex(index=GROUPS, columns=list(STATUS_COLORS)) \
        .to_csv(TAB / "within_subtype_concordant_genes.csv")
    summary = {
        "genes": len(d), "marks": len(marks), **{f"marks_{s}": int(c.get(s, 0)) for s in STATUS_COLORS},
        "linked_negative": int(((marks["status"] == "linked") & (marks["within_subtype"] < 0)).sum()),
        "linked_positive": int(((marks["status"] == "linked") & (marks["within_subtype"] > 0)).sum()),
        "label_with_varying_expression": int(((marks["status"] == "label") & marks["expression_varies"]).sum()),
        "marks_unclear_single_group_link": int(((marks["status"] == "unclear") & marks["single_group_link"]).sum()),
        "marks_pooled_ge_0.3": len(looks),
        "marks_pooled_ge_0.3_by_status": looks["status"].value_counts().to_dict(),
        "train_links": len(cand),
        "train_links_confirmed_in_test": int((cand["within_test"] * np.sign(cand["within_train"]) >= CONFIRM).sum()),
        "matched_linked_share": float((matched["status"] == "linked").mean()),
        "swap_pool_linked": n_linked, "swap_pool_label": n_label,
    }
    def compare(a, b):
        t = [[int(a.sum()), int((~a).sum())], [int(b.sum()), int((~b).sum())]]
        ci = fisher_exact(t)
        return {"share_a": float(a.mean()), "share_b": float(b.mean()), "n_a": len(a), "n_b": len(b),
                "odds_ratio": float(ci.statistic), "fisher_p": float(ci.pvalue)}

    link = lambda t: (t["status"] == "linked").values
    strong = lambda t, c: (t[c].abs() >= LINK).values
    vm, vr = marks[marks["expression_varies"]], ref[ref["expression_varies"]]
    summary["marks_vs_matched_linked"] = compare(link(marks), link(matched))
    summary["varying_marks_vs_varying_nonmarks_linked"] = compare(link(vm), link(vr))
    summary["varying_marks_status"] = vm["status"].value_counts().to_dict()
    summary["model_cpgs_vs_other_inputs_pooled"] = compare(strong(cg[cg["model_top50"]], "pooled"),
                                                          strong(cg[~cg["model_top50"]], "pooled"))
    summary["model_cpgs_vs_other_inputs_within"] = compare(strong(cg[cg["model_top50"]], "within_subtype"),
                                                          strong(cg[~cg["model_top50"]], "within_subtype"))
    summary["linked_marks_replicated_in_2_or_more_groups"] = int(sum(
        sum(abs(r[f"within_{g}"]) >= 0.25 and r[f"within_{g}"] * r["within_subtype"] > 0 for g in GROUPS) >= 2
        for _, r in marks[marks["status"] == "linked"].iterrows()))
    json.dump(summary, open(TAB / "within_subtype_summary.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))
    print(pd.DataFrame(rows).round(3).T.to_string())
    print(by, sw.round(3), pd.DataFrame(grid).round(3), sep="\n")
    print(d.loc[[g for g in SHOW if g in d.index],
                ["marks_group", "max_delta_train", "pooled", "within_subtype", "within_test", "within_adjusted",
                 "status", "subgroup_mark"]].round(2))
    figures(d, marks, M, X, m, x, grp, by, swap)


def figures(d, marks, M, X, m, x, grp, by, swap):
    # one linked gene and one label gene, all tumours and then centred within subtype
    pos = {g: i for i, g in enumerate(d.index)}
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 7))
    for row, g in zip(axes, ["VRK2", "RCVRN"]):
        i = pos[g]
        for ax, a, b, r, t in [(row[0], M[i], X[i], d.loc[g, "pooled"], "all tumours together"),
                               (row[1], m[i], x[i], d.loc[g, "within_subtype"], "centred within subtype")]:
            for gr in GROUPS:
                s = grp == gr
                ax.scatter(a[s], b[s], s=11, color=GROUP_COLORS[gr], alpha=0.75, linewidths=0, label=gr)
            ax.set_title(f"{g}, {t}: rho {r:.2f}", loc="left", fontsize=10)
            ax.set_xlabel("promoter beta" + ("" if ax is row[0] else ", minus subtype mean"))
            ax.set_ylabel("log2 expression" + ("" if ax is row[0] else ", minus subtype mean"))
    axes[0, 0].legend(frameon=False, fontsize=8, markerscale=1.6)
    sns.despine()
    fig.tight_layout()
    fig.savefig(FIG / "within_subtype_examples.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 6))
    for s in ["unclear", "label", "linked"]:
        t = marks[marks["status"] == s]
        ax.scatter(t["pooled"], t["within_subtype"], s=14, color=STATUS_COLORS[s], linewidths=0, alpha=0.8,
                   label=f"{s} ({len(t)})")
    ax.plot([-0.9, 0.9], [-0.9, 0.9], color="#888", lw=0.8, ls="--")
    ax.axhline(0, color="#888", lw=0.6)
    for g in SHOW:
        if g in marks.index:
            ax.annotate(g, (marks.loc[g, "pooled"], marks.loc[g, "within_subtype"]), fontsize=8,
                        textcoords="offset points", xytext=(4, 3))
    ax.set_xlabel("correlation across all tumours")
    ax.set_ylabel("correlation within subtypes")
    ax.set_title("Subgroup-marking promoters: methylation against expression", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    sns.despine()
    fig.tight_layout()
    fig.savefig(FIG / "within_subtype_pooled_vs_within.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 2.8))
    share, left = by.div(by.sum(axis=1), axis=0).iloc[::-1], np.zeros(len(by))
    for s in STATUS_COLORS:
        ax.barh(share.index, share[s], left=left, color=STATUS_COLORS[s], height=0.6, edgecolor="white", label=s)
        for y, (v, l0, c) in enumerate(zip(share[s], left, by.iloc[::-1][s])):
            if v > 0.04:
                ax.text(l0 + v / 2, y, str(c), ha="center", va="center", fontsize=8,
                        color="black" if s == "unclear" else "white")
        left += share[s].values
    ax.set_xlabel("share of the promoters that mark each subgroup (number = genes)")
    ax.set_xlim(0, 1)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1))
    sns.despine(left=True)
    fig.tight_layout()
    fig.savefig(FIG / "within_subtype_by_group.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, col, t in zip(axes, ["test", "external"], ["Held-out Cavalli tumours", "Hovestadt tumours, other laboratory"]):
        for s, off in [("linked", -0.06), ("label", 0.06)]:
            a = swap[swap["gene_set"] == s].groupby("n_genes")[col].agg(["mean", "std"])
            ax.errorbar(np.arange(len(a)) + off, a["mean"], yerr=a["std"], color=STATUS_COLORS[s], marker="o",
                        ms=5, lw=1.8, elinewidth=1, label=f"{s} promoters only")
        ax.set_xticks(range(len(SIZES)), SIZES)
        ax.set_xlabel("number of genes given to the classifier")
        ax.set_title(t, loc="left", fontsize=10)
    axes[0].set_ylabel("balanced accuracy, 4 subgroups")
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    sns.despine()
    fig.tight_layout()
    fig.savefig(FIG / "within_subtype_swap.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
