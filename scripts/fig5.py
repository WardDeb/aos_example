import sys
from itertools import repeat
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from gimmemotifs.motif import read_motifs
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.gridspec import GridSpecFromSubplotSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.stats import zscore
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

MOI = ["Cluster_1", "Cluster_66"]
MOI_names = ["LEF1,TCF7,TCF7L1,...", "RUNX1,RUNX2,RUNX3,..."]
pfms = dict(
    [
        (m.id, m)
        for m in read_motifs(str("data/immgen/time_diff_consensus_motifs.pfm"))
        if m.id in MOI
    ]
)
motifs = [m for m in pfms.keys()]

gp_res_pred = pd.read_csv("data/immgen/time_diff_acc_pred.tsv", sep="\t", index_col=0)
gp_res_ktable = pd.read_csv("data/immgen/time_diff_k_table.tsv", sep="\t", index_col=0)
# footprints
LEFdic = {}
with open("data/immgen/Cluster_1.txt") as f:
    for line in f:
        if not line.startswith("#"):
            cond = (
                line.strip()
                .split()[0]
                .replace("_corrected", "")
                .replace("T4", "CD4")
                .replace("T8", "CD8")
                .replace("preT_", "")
                .replace("DN2b", "DN2")
            )
            k = line.strip().split()[1].replace("Cluster_1-time_diff_", "")
            if cond != "CD8":
                measures = [float(i) for i in line.strip().split()[2].split(",")]
                bpIndex = [i for i in range(-60, 60, 1)]
                if cond not in LEFdic:
                    LEFdic[cond] = {}
                LEFdic[cond][k] = [bpIndex, measures]
RUNXdic = {}
with open("data/immgen/Cluster_66.txt") as f:
    for line in f:
        if not line.startswith("#"):
            cond = (
                line.strip()
                .split()[0]
                .replace("_corrected", "")
                .replace("T4", "CD4")
                .replace("T8", "CD8")
                .replace("preT_", "")
                .replace("DN2b", "DN2")
            )
            k = line.strip().split()[1].replace("Cluster_66-time_diff_", "")
            if cond != "CD8":
                measures = [float(i) for i in line.strip().split()[2].split(",")]
                bpIndex = [i for i in range(-60, 60, 1)]
                if cond not in RUNXdic:
                    RUNXdic[cond] = {}
                RUNXdic[cond][k] = [bpIndex, measures]


timepoints = ["DN1", "DN2", "DN3", "TDP", "CD4"]
xpos = np.arange(len(timepoints))

fig = plt.figure(figsize=(12, 4), constrained_layout=True)
gs_outer = fig.add_gridspec(3, 7)
_x = fig.add_subplot(gs_outer[0, 0])
pfms[MOI[0]].plot_logo(ax=_x, title=False, ylabel=True)
_x.set_axis_off()
_x.set_title("LEF1")

_x = fig.add_subplot(gs_outer[1, 0])
pfms[MOI[1]].plot_logo(ax=_x, title=False, ylabel=True)
_x.set_axis_off()
_x.set_title("RUNX1")

_x = fig.add_subplot(gs_outer[2, 0])
pfms[MOI[1]].plot_logo(ax=_x, title=False, ylabel=True)
_x.set_axis_off()
_x.set_title("RUNX1")

kcols = {
    0: "#1f77b4",
    1: "#ff7f0e",
    2: "#2ca02c",
    3: "#d62728",
    4: "#9467bd",
    5: "#8c564b",
}

ax0 = None
row_k_k = [
    [0, 1, "k1", "LEF"],
    [1, 2, "k2", "RUNX"],
    [2, 3, "k3", "RUNX"],
]

for rowtup in row_k_k:
    row, k, kstr, mot = rowtup
    s = gp_res_pred.loc[gp_res_ktable[gp_res_ktable["k"] == k].index]
    s = s.loc[s.std(axis=1) > 0]
    s = s.apply(lambda r: (r - r.mean()) / r.std(), axis=1).mean(axis=0)

    if row == 0:
        _x = fig.add_subplot(gs_outer[row, 1])
        ax0 = _x
    else:
        _x = fig.add_subplot(gs_outer[row, 1], sharey=ax0)

    _x.plot(s.index, s.values, marker="o", linewidth=2, color=kcols[k])
    _x.axhline(0, color="gray", linestyle="--", linewidth=1)
    _labels = [l.get_text() for l in _x.get_xticklabels()]
    _labels = [
        l.replace("preT_", "").replace("2b", "2").replace("T4", "CD4") for l in _labels
    ]
    _x.set_yticklabels([])
    if row == 2:
        ticks = _x.get_xticks()
        _x.set_xticks(ticks)
        _x.set_xticklabels(_labels)
    else:
        _x.set_xticklabels([])

    _x.yaxis.set_label_position("right")
    _x.set_ylabel(f"k={k}")

row_k_k_minmax = []
for ix, rowtup in enumerate(row_k_k):
    row, k, kstr, mot = rowtup
    ymin, ymax = float("inf"), float("-inf")
    for timepoint in timepoints:
        if mot == "RUNX":
            y = RUNXdic[timepoint][kstr][1]
        elif mot == "LEF":
            y = LEFdic[timepoint][kstr][1]
        ymin = min(ymin, min(y))
        ymax = max(ymax, max(y))
    row_k_k_minmax.append([row, k, kstr, mot, ymin, ymax])

# k = 0 LEF1
for cix, timepoint in enumerate(["DN1", "DN2", "DN3", "TDP", "CD4"]):
    row, k, kstr, mot, ymin, ymax = row_k_k_minmax[0]
    _ax = fig.add_subplot(gs_outer[0, cix + 2], frameon=False)
    _ax.set_ylim(ymin, ymax)

    x = np.array(LEFdic[timepoint][kstr][0])
    y = np.array(LEFdic[timepoint][kstr][1])
    _ax.set_ylim(min(y), max(y))
    window = 5
    y_smooth = np.convolve(y, np.ones(window) / window, mode="same")

    sns.lineplot(x=x, y=y_smooth, ax=_ax, lw=1)
    _ax.set_title(timepoint)
    _ax.set_xticklabels([])
    _ax.set_yticklabels([])
    _ax.axvline(-7, color="red", alpha=0.4, linestyle="--", linewidth=1)
    _ax.axvline(7, color="red", alpha=0.4, linestyle="--", linewidth=1)


# k = 1 RUNX
for cix, timepoint in enumerate(["DN1", "DN2", "DN3", "TDP", "CD4"]):
    row, k, kstr, mot, ymin, ymax = row_k_k_minmax[1]
    _ax = fig.add_subplot(gs_outer[1, cix + 2], frameon=False)
    _ax.set_ylim(ymin, ymax)

    x = np.array(RUNXdic[timepoint][kstr][0])
    y = np.array(RUNXdic[timepoint][kstr][1])
    window = 5
    y_smooth = np.convolve(y, np.ones(window) / window, mode="same")

    sns.lineplot(x=x, y=y_smooth, ax=_ax, lw=1)
    _ax.set_xticklabels([])
    _ax.set_yticklabels([])
    _ax.axvline(-5, color="red", alpha=0.4, linestyle="--", linewidth=1)
    _ax.axvline(5, color="red", alpha=0.4, linestyle="--", linewidth=1)

# k = 5 RUNX
for cix, timepoint in enumerate(["DN1", "DN2", "DN3", "TDP", "CD4"]):
    row, k, kstr, mot, ymin, ymax = row_k_k_minmax[2]
    _ax = fig.add_subplot(gs_outer[2, cix + 2], frameon=False)
    _ax.set_ylim(ymin, ymax)

    x = np.array(RUNXdic[timepoint][kstr][0])
    y = np.array(RUNXdic[timepoint][kstr][1])
    window = 5
    y_smooth = np.convolve(y, np.ones(window) / window, mode="same")

    sns.lineplot(x=x, y=y_smooth, ax=_ax, lw=1)
    _ax.set_xticklabels([])
    _ax.set_yticklabels([])
    _ax.axvline(-5, color="red", alpha=0.4, linestyle="--", linewidth=1)
    _ax.axvline(5, color="red", alpha=0.4, linestyle="--", linewidth=1)

Path("results/").mkdir(exist_ok=True)
fig.savefig("results/fig5.png", dpi=300)
fig.savefig("results/fig5.pdf", dpi=300)
