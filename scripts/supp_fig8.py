from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

norm_pred = pd.read_csv("data/cele/time_gp_acc_pred.tsv", sep="\t", index_col=0)
norm_pred_sd = pd.read_csv("data/cele/time_gp_acc_pred_std.tsv", sep="\t", index_col=0)

pred = pd.read_csv(
    "data/cele/inttest_time_gp_treatment_acc_pred.tsv", sep="\t", index_col=0
)
pred_sd = pd.read_csv(
    "data/cele/inttest_time_gp_treatment_acc_pred_std.tsv", sep="\t", index_col=0
)
res = pd.read_csv(
    "data/cele/inttest_time_gp_treatment_gp_results.tsv", sep="\t", index_col=0
)
norm_counts = pd.read_table(
    "data/cele/time_gp_counts_norm.tsv",
    sep="\t",
    index_col=0,
)

pix = ["IV|11225152|11226824", "II|12965557|12965977", "V|10423314|10423552"]

fig, ax = plt.subplots(nrows=len(pix), figsize=(10, 10))
for n, i in enumerate(pix):
    peak = pd.DataFrame(norm_counts.loc[i])
    peak.columns = ["Accessibility"]
    peak["Group"] = ["Auxin" if "Auxin" in i else "EtOH" for i in peak.index]
    peak["time"] = [float(i.split("_")[1].replace("h", "")) for i in peak.index]

    _ax = ax[n]

    y = pred.loc[i]
    x = (
        y[y["interaction"] == "auxin"]
        .drop(columns=["interaction"])
        .columns.astype(float)
        .values.flatten()
    )
    y_aux = (
        y[y["interaction"] == "auxin"].drop(columns=["interaction"]).values.flatten()
    )
    y_etoh = (
        y[y["interaction"] == "etoh"].drop(columns=["interaction"]).values.flatten()
    )
    ysd = pred_sd.loc[i]
    ysd_aux = (
        ysd[ysd["interaction"] == "auxin"]
        .drop(columns=["interaction"])
        .values.flatten()
    )
    ysd_etoh = (
        ysd[ysd["interaction"] == "etoh"].drop(columns=["interaction"]).values.flatten()
    )

    ynorm = norm_pred.loc[i]
    xnorm = norm_pred.loc[i].index.astype(float).values
    ynorm_sd = norm_pred_sd.loc[i]

    sns.lineplot(x=x, y=y_aux, ax=_ax)
    _ax.fill_between(x, y_aux - ysd_aux, y_aux + ysd_aux, alpha=0.2)
    sns.lineplot(x=x, y=y_etoh, ax=_ax)
    _ax.fill_between(x, y_etoh - ysd_etoh, y_etoh + ysd_etoh, alpha=0.2)
    sns.lineplot(x=xnorm, y=ynorm, ax=_ax, color="#7f7f7f", linestyle="--")
    _ax.fill_between(
        xnorm, ynorm - ynorm_sd, ynorm + ynorm_sd, alpha=0.2, color="#7f7f7f"
    )
    if n == 1:
        leg = True
    else:
        leg = False

    sns.scatterplot(
        data=peak,
        x=peak["time"].astype(float),
        y="Accessibility",
        ax=_ax,
        style="Group",
        hue="Group",
        legend=leg,
    )
    if n != 2:
        _ax.set_xlabel("")

Path("results/supplemental/").mkdir(exist_ok=True, parents=True)
fig.savefig("results/supplemental/supp_figure_8.png", dpi=300)
fig.savefig("results/supplemental/supp_figure_8.pdf", dpi=300)
