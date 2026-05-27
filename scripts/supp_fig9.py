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

distances = pd.read_table("data/immgen/time_diff_distances.tsv", sep="\t", index_col=0)
gp_res = pd.read_csv("data/immgen/time_diff_gp_results.tsv", sep="\t", index_col=0)
gp_res_pred = pd.read_csv("data/immgen/time_diff_acc_pred.tsv", sep="\t", index_col=0)
gp_res_ktable = pd.read_csv("data/immgen/time_diff_k_table.tsv", sep="\t", index_col=0)

fig, ax = plt.subplots(
    nrows=4, ncols=3, figsize=(12, 10), constrained_layout=True, sharex="col"
)

distances = distances.loc[gp_res[gp_res["FDR"] < 0.01].index].copy()
x_labels = ["preT_DN1-preT_DN2b", "preT_DN2b-preT_DN3", "preT_DN3-TDP", "TDP-T4"]
kmeans = KMeans(n_clusters=4, random_state=0)
distances["cluster"] = kmeans.fit_predict(distances[x_labels])
distances = distances.sort_values("cluster")
distances["cluster"] = pd.Categorical(
    distances["cluster"], categories=distance_korder, ordered=True
)
distances["clustername"] = distances["cluster"].map(distance_kname)

palette = sns.color_palette("flare", as_cmap=True)
korder = [0, 1, 3, 2]

normed = [(v - min(korder)) / (max(korder) - min(korder)) for v in korder]
clcolors = [palette(v) for v in normed]

for rix, cl in enumerate(korder):
    _ax = ax[rix, 0]
    ddf = distances[distances["cluster"] == cl]
    distancesm = ddf.melt(id_vars=["cluster", "clustername"])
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
    for i, (idx, row) in enumerate(
        ddf.drop(columns=["cluster", "clustername"]).iterrows()
    ):
        _ax.plot(
            ddf.drop(columns=["cluster", "clustername"]).columns,
            row.values,
            alpha=0.01,
            color=clcolors[cl],
        )
    _ax.tick_params(axis="x", labelrotation=90)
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
    _ax.axvline(x=0 + rix, color="gray", linestyle="--")
    _ax.axvline(x=1 + rix, color="gray", linestyle="--")
    _ax.set_ylim(-3, 3)
    _ax.set_ylabel("Z score mean pred. acc.")
    _ax.tick_params(axis="x", labelrotation=90)

    for i, (idx, row) in enumerate(zscores.iterrows()):
        _ax.plot(zscores.columns, row.values, alpha=0.05, color=linecols[i])

Path("results/supplemental/").mkdir(exist_ok=True, parents=True)
fig.savefig("results/supplemental/supp_figure_9.png", dpi=300)
fig.savefig("results/supplemental/supp_figure_9.pdf", dpi=300)
