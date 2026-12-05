from pathlib import Path

import matplotlib as mpl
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


def peak_label(specpeak):
    chrom, start, end = specpeak.split("|")
    return f"chr{chrom}:{start}-{end}"

gp_res_ktable = pd.read_csv("data/immgen/time_diff_k_table.tsv", sep="\t", index_col=0)
gp_res_pred = pd.read_csv("data/immgen/time_diff_acc_pred.tsv", sep="\t", index_col=0)
gp_res_pred_sd = pd.read_csv(
    "data/immgen/time_diff_acc_pred_std.tsv", sep="\t", index_col=0
)
gp_res_pred = gp_res_pred.loc[gp_res_ktable.index]
gp_res_pred_sd = gp_res_pred_sd.loc[gp_res_ktable.index]
gp_res = pd.read_csv("data/immgen/time_diff_gp_results.tsv", sep="\t", index_col=0)
norm_counts = pd.read_table(
    "data/immgen/time_diff_counts_norm.tsv", sep="\t", index_col=0
)
distances = pd.read_table(
    "data/immgen/time_diff_distances_k_table.tsv", sep="\t", index_col=0
)

fig = plt.figure(figsize=(12, 10), constrained_layout=True)
gs = fig.add_gridspec(nrows=6, ncols=4)

ax0 = fig.add_subplot(gs[0:2, 0:3])
ax1 = fig.add_subplot(gs[0:2, 3:4])

ax2 = fig.add_subplot(gs[2:4, 0:2])
ax3 = fig.add_subplot(gs[2:4, 2:4])

ax4 = fig.add_subplot(gs[4:6, 0:2])
ax5 = fig.add_subplot(gs[4:6, 2:4])

ax = [ax0, ax1, ax2, ax3, ax4, ax5]


######################################################## TIME GP ########################################################
_ax = ax[0]
_ax.set_title("GP differentiation")
_ax.set_ylabel("Z score mean pred. acc.")

for _k in sorted(gp_res_ktable["k"].unique()):
    s = gp_res_pred.loc[gp_res_ktable[gp_res_ktable["k"] == _k].index]
    npeaks = len(s)
    s = s.loc[s.std(axis=1) > 0]
    s = s.apply(lambda r: (r - r.mean()) / r.std(), axis=1).mean(axis=0)

    (line,) = _ax.plot(s.index, s.values, marker="o", linewidth=2)

    y_last = s.iloc[-1]
    x_last = len(s.index) - 0.85

    # colored dot
    _ax.scatter(x_last, y_last, color=line.get_color(), s=28, zorder=5)

    # text label

    _ax.text(
        x_last + 0.05,
        y_last,
        f"k={int(_k)}, n={npeaks}",
        fontsize=9,
        va="center",
        ha="left",
    )
_ax.set_xlim(-0.5, len(s.index))
_ax.set_ylim(-2.5, 2.5)

ticks = _ax.get_xticks()
labels = [l.get_text() for l in _ax.get_xticklabels()]
labels = [
    l.replace("preT_", "").replace("2b", "2").replace("T4", "CD4") for l in labels
]

_ax.set_xticks(ticks)
_ax.set_xticklabels(labels)


################################ p-value ################################
_ax = ax[1]

sns.histplot(
    data=gp_res,
    x="p_value",
    ax=_ax,
    stat="probability",
    binwidth=0.01,
    binrange=(0, 1),
)
_ax.axvline(0.01, ls="--", c="red", alpha=0.3)
_ax.set_xlabel("p-value")
_ax.set_ylabel("Fraction of peaks")

############################### example 1 #################################
_ax = ax[2]
specpeak = "6|127450914|127451243"
k = int(gp_res_ktable.loc[specpeak]["k"])
peak = pd.DataFrame(norm_counts.loc[specpeak])
peak.columns = ["Accessibility"]
peak["time"] = [
    i.replace("_Th_rep1", "")
    .replace("_Th_rep2", "")
    .replace("_4", "4")
    .replace("_DP", "DP")
    for i in peak.index
]
y = gp_res_pred.loc[specpeak]
x = y.index
y_sd = gp_res_pred_sd.loc[specpeak]
sns.lineplot(x=x, y=y, ax=_ax, color=f"C{k}")
_ax.fill_between(x, y - y_sd, y + y_sd, alpha=0.2, color=f"C{k}")
sns.scatterplot(data=peak, x=peak["time"], y="Accessibility", ax=_ax, color=f"C{k}")

_ax.set_title(f"{peak_label(specpeak)}, k={k}")
_ax.set_xlabel("")
_ax.set_ylabel("norm. acc.")
ticks = _ax.get_xticks()
labels = [l.get_text() for l in _ax.get_xticklabels()]
labels = [
    l.replace("preT_", "").replace("2b", "2").replace("T4", "CD4") for l in labels
]

_ax.set_xticks(ticks)
_ax.set_xticklabels(labels)

############################### example 2 #################################
_ax = ax[3]
specpeak = "1|189562664|189563603"
k = int(gp_res_ktable.loc[specpeak]["k"])
peak = pd.DataFrame(norm_counts.loc[specpeak])
peak.columns = ["Accessibility"]
peak["time"] = [
    i.replace("_Th_rep1", "")
    .replace("_Th_rep2", "")
    .replace("_4", "4")
    .replace("_DP", "DP")
    for i in peak.index
]
y = gp_res_pred.loc[specpeak]
x = y.index
y_sd = gp_res_pred_sd.loc[specpeak]
sns.lineplot(x=x, y=y, ax=_ax, color=f"C{k}")
_ax.fill_between(x, y - y_sd, y + y_sd, alpha=0.2, color=f"C{k}")
sns.scatterplot(data=peak, x=peak["time"], y="Accessibility", ax=_ax, color=f"C{k}")

_ax.set_title(f"{peak_label(specpeak)}, k={k}")
_ax.set_xlabel("")
_ax.set_ylabel("norm. acc.")
ticks = _ax.get_xticks()
labels = [l.get_text() for l in _ax.get_xticklabels()]
labels = [
    l.replace("preT_", "").replace("2b", "2").replace("T4", "CD4") for l in labels
]

_ax.set_xticks(ticks)
_ax.set_xticklabels(labels)

########################## distances #################################
_ax = ax[4]
x_labels = ["preT_DN1-preT_DN2b", "preT_DN2b-preT_DN3", "preT_DN3-TDP", "TDP-T4"]
distances = distances.sort_values("k")
distances["k"] = pd.Categorical(
    distances["k"], categories=distance_korder, ordered=True
)
distances["clustername"] = distances["k"].map(distance_kname)

distancesm = distances.melt(id_vars=["k", "clustername"])

sns.boxplot(
    data=distancesm,
    x="variable",
    y="value",
    hue="clustername",
    ax=_ax,
    showfliers=False,
    palette="flare",
)
_ax.legend(title="Cluster", frameon=True, facecolor="white", edgecolor="black")
_ax.set_xlim(-0.5, 5)
_ax.tick_params(axis="x", labelrotation=90)
_ax.set_xlabel("")
_ax.set_ylabel("pseudodistance")
_ax.set_title("Relative distances")
ticks = _ax.get_xticks()
labels = [l.get_text() for l in _ax.get_xticklabels()]
labels = [
    l.replace("preT_", "").replace("2b", "2").replace("T4", "CD4") for l in labels
]

_ax.set_xticks(ticks)
_ax.set_xticklabels(labels)

############################### cluster1 #################################
_ax = ax[5]
distancepeaks = gp_res_pred.loc[distances[distances["k"] == 1].index]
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

for i, (idx, row) in enumerate(zscores.iterrows()):
    _ax.plot(zscores.columns, row.values, alpha=0.05, color=linecols[i])
_ax.set_title("distance cluster DN1-DN2")

ticks = _ax.get_xticks()
labels = [l.get_text() for l in _ax.get_xticklabels()]
labels = [
    l.replace("preT_", "").replace("2b", "2").replace("T4", "CD4") for l in labels
]

_ax.set_xticks(ticks)
_ax.set_xticklabels(labels)
_ax.axvline(x=0, color="gray", linestyle="--")
_ax.axvline(x=1, color="gray", linestyle="--")

_ax.set_ylabel("Z score mean pred. acc.")

## LABELS ##
title_font = mpl.rcParams["axes.titlesize"]
for i, label in enumerate(["A", "B", "C", "D", "E", "F"]):
    ax[i].annotate(
        label,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(-12, 12),
        textcoords="offset points",  # constant physical offset
        ha="right",
        va="top",
        fontsize=title_font,
        fontweight="bold",
    )


Path("results").mkdir(exist_ok=True)
fig.savefig("results/fig4.png", dpi=300)
fig.savefig("results/fig4.pdf", dpi=300)
