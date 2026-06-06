from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import tomllib
from scipy.stats import zscore
from sklearn.cluster import KMeans

with open("parameters.toml", "rb") as f:
    params = tomllib.load(f)
    distance_kname = {int(k): v for k, v in params["distance_kname"].items()}
    distance_korder = [int(x) for x in params["distance_korder"]]

distances = pd.read_table(
    "data/immgen/time_diff_distances_k_table.tsv", sep="\t", index_col=0
)
gp_res = pd.read_csv("data/immgen/time_diff_gp_results.tsv", sep="\t", index_col=0)
gp_res_pred = pd.read_csv("data/immgen/time_diff_acc_pred.tsv", sep="\t", index_col=0)
gp_res_ktable = pd.read_csv("data/immgen/time_diff_k_table.tsv", sep="\t", index_col=0)

fig, ax = plt.subplots(
    nrows=len(distance_korder),
    ncols=3,
    figsize=(12, 10),
    constrained_layout=True,
    sharex="col",
)


x_labels = ["DN1-DN2", "DN2-DN3", "DN3-TDP", "TDP-T4"]
distances = distances.sort_values("k")
distances["k"] = pd.Categorical(
    distances["k"], categories=distance_korder, ordered=True
)
distances["clustername"] = distances["k"].map(distance_kname)

palette = sns.color_palette("flare", as_cmap=True)

normed = [
    (v - min(distance_korder)) / (max(distance_korder) - min(distance_korder))
    for v in distance_korder
]
clcolors = [palette(v) for v in normed]

for rix, cl in enumerate(distance_korder):
    _ax = ax[rix, 0]
    ddf = distances[distances["k"] == cl]
    distancesm = ddf.melt(id_vars=["k", "clustername"])
    sns.boxplot(
        data=distancesm,
        x="variable",
        y="value",
        ax=_ax,
        showfliers=False,
        color=clcolors[cl],
    )
    _ax.set_xlabel("")
    _ax.set_ylabel("pseudodistance")
    _ax.tick_params(axis="x", labelrotation=90)
    _ax.set_xticklabels(
        [
            i.replace("preT_", "").replace("b", "").replace("T4", "CD4")
            for i in ddf.drop(columns=["k", "clustername"]).columns
        ]
    )
    _ax.text(
        -0.3,
        0.5,
        f"cluster {distance_kname[cl]} \n n={len(ddf)}",
        transform=_ax.transAxes,
        va="center",
        ha="right",
        rotation=0,
        fontsize=plt.rcParams["axes.titlesize"],
        fontweight=plt.rcParams["axes.titleweight"],
    )

    # Dist patterns
    _ax = ax[rix, 1]
    for i, (idx, row) in enumerate(ddf.drop(columns=["k", "clustername"]).iterrows()):
        _ax.plot(
            ddf.drop(columns=["k", "clustername"]).columns,
            row.values,
            alpha=0.01,
            color=clcolors[cl],
        )
    _ax.tick_params(axis="x", labelrotation=90)
    _ax.set_xticklabels(
        [
            i.replace("preT_", "").replace("b", "").replace("T4", "CD4")
            for i in ddf.drop(columns=["k", "clustername"]).columns
        ]
    )

    # Acc patterns
    _ax = ax[rix, 2]
    distancepeaks = gp_res_pred.loc[ddf.index]
    zscores = pd.DataFrame(zscore(distancepeaks, axis=1))
    zscores.columns = distancepeaks.columns
    zscores.index = distancepeaks.index
    tdf = zscores.mean(axis=0)
    linecols = list(
        gp_res_ktable.loc[zscores.index]["k"].map(
            {
                0: "#1f77b4",
                1: "#ff7f0e",
                2: "#2ca02c",
                3: "#d62728",
                4: "#9467bd",
                5: "#8c564b",
            }
        )
    )
    zscores.columns = [
        i.replace("preT_", "").replace("b", "").replace("T4", "CD4")
        for i in zscores.columns
    ]
    cl_pos_1, cl_pos_2 = distance_kname[cl].replace("*", "").split("-")
    cl_pos_1 = list(zscores.columns).index(cl_pos_1)
    cl_pos_2 = list(zscores.columns).index(cl_pos_2)
    _ax.axvline(x=cl_pos_1, color="gray", linestyle="--")
    _ax.axvline(x=cl_pos_2, color="gray", linestyle="--")
    _ax.set_ylim(-3, 3)
    _ax.set_ylabel("")
    _ax.tick_params(axis="x", labelrotation=90)

    for i, (idx, row) in enumerate(zscores.iterrows()):
        _ax.plot(zscores.columns, row.values, alpha=0.05, color=linecols[i])

ax[0, 0].set_title("Pseudodistance")
ax[0, 1].set_title("Pseudodistance")
ax[0, 2].set_title("Z score mean pred. acc.")

Path("results/supplemental/").mkdir(exist_ok=True, parents=True)
fig.savefig("results/supplemental/supp_figure_9.png", dpi=300)
fig.savefig("results/supplemental/supp_figure_9.pdf", dpi=300)
