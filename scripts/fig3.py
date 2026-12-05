from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tomllib
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

with open("parameters.toml", "rb") as f:
    params = tomllib.load(f)
    sam_2_lab = params["cele_sample_to_labels"]


def peak_label(specpeak):
    chrom, start, end = specpeak.split("|")
    return f"chr{chrom}:{start}-{end}"

bluescol = [
    mpl.colors.to_hex(c) for c in mpl.colormaps["cividis"](np.linspace(0, 1, 11))
]


fig = plt.figure(figsize=(14, 10), constrained_layout=True)
gs = fig.add_gridspec(nrows=8, ncols=4)

ax0 = fig.add_subplot(gs[0, 0:2])
ax1 = fig.add_subplot(gs[1, 0:2])
ax2 = fig.add_subplot(gs[0:2, 2:4])

ax3 = fig.add_subplot(gs[2:4, 0:3])
ax4 = fig.add_subplot(gs[2:4, 3:4])

ax5 = fig.add_subplot(gs[4:6, 0:2])
ax6 = fig.add_subplot(gs[4:6, 2:4])

ax7 = fig.add_subplot(gs[6:8, 0:2])
ax8 = fig.add_subplot(gs[6:8, 2:4])

ax6.sharey(ax5)
ax7.sharey(ax5)
ax8.sharey(ax5)

ax = [ax0, ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8]


pca_colors = {}
for sam in sam_2_lab.keys():
    ix = int(sam.split("_")[1].replace("h", "")) - 22
    pca_colors[sam] = bluescol[ix]

########################################## FRIP scores ###############################################################
_ax = ax0
_ax.set_title("FRiP scores")
pal = sns.cubehelix_palette(10, rot=-0.25, light=0.7)
df = pd.read_csv(
    "data/cele/fripscores.txt", sep="\t", index_col=None, header=0, comment="#"
)
df["treatment"] = [i.split("_")[0] for i in df["Sample"]]
df["time"] = [int(i.split("_")[1].replace("h", "")) for i in df["Sample"]]
df.sort_values(by=["time", "FRiP"], inplace=True, ascending=True)
_tdf = df[df["treatment"] == "Auxin"]
sns.barplot(
    data=_tdf,
    x="Sample",
    y="FRiP",
    palette=[pca_colors[sample] for sample in _tdf["Sample"]],
    hue="Sample",
    legend=False,
    ax=_ax,
)

_ax.set(xlabel="", ylabel="Auxin")
_ax.set_xticks(np.arange(_tdf["time"].nunique()) * 2 + 0.5, labels=[])

_ax = ax1
_tdf = df[df["treatment"] == "EtOH"]
sns.barplot(
    data=_tdf,
    x="Sample",
    y="FRiP",
    palette=[pca_colors[sample] for sample in _tdf["Sample"]],
    hue="Sample",
    legend=False,
    ax=_ax,
)
_ax.set(xlabel="", ylabel="EtOH")
times = _tdf["time"].unique()
_ax.set_xticks(np.arange(len(times)) * 2 + 0.5)
_ax.set_xticklabels([f"{t}h" for t in times])

# ########################################## PCA  ###############################################################
_ax = ax2
_ax.set_title("PCA")

counts = pd.read_csv("data/cele/counts.tsv", sep="\t")
counts = counts.drop(columns=["#chr", "start", "end"])

norm = counts / counts.sum(axis=0) * 1e6
log = np.log1p(norm)
var = log.var(axis=1)
top_peaks = log.loc[var.sort_values(ascending=False).head(1000).index]
X = top_peaks.T
X_scaled = StandardScaler().fit_transform(X)
pca = PCA(n_components=2)
pcs = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(pcs, index=X.index, columns=["PC1", "PC2"])
pca_df["col"] = pca_df.index.map(pca_colors)
pca_df["treatment"] = [i.split("_")[0] for i in pca_df.index]
sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue="col",
    ax=_ax,
    palette={c: c for c in pca_df["col"].unique()},
    style="treatment",
)
handles, labels = _ax.get_legend_handles_labels()
style_start = labels.index("treatment")
_ax.legend(
    handles[style_start + 1 :],
    labels[style_start + 1 :],
    title="Group",
    frameon=True,
    facecolor="white",
    edgecolor="black",
)

cmap = mpl.colormaps["cividis"]
norm = mpl.colors.Normalize(vmin=22, vmax=31)
sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = plt.colorbar(sm, ax=_ax)
cbar.set_label("Timepoint (h)")
pc1_var = pca.explained_variance_ratio_[0] * 100
pc2_var = pca.explained_variance_ratio_[1] * 100
_ax.set_xlabel(f"PC1 ({pc1_var:.1f}%)")
_ax.set_ylabel(f"PC2 ({pc2_var:.1f}%)")

######################################################## TIME GP ########################################################
_ax = ax[3]
_ax.set_xlim(-1, 11)
_ax.set_ylim(-2.5, 2.5)
_ax.set_title("GP time")
_ax.set_ylabel("Z score mean pred. acc.")
gp_res_ktable = pd.read_csv("data/cele/time_gp_k_table.tsv", sep="\t", index_col=0)
gp_res_pred = pd.read_csv("data/cele/time_gp_acc_pred.tsv", sep="\t", index_col=0)
gp_res_pred_sd = pd.read_csv(
    "data/cele/time_gp_acc_pred_std.tsv", sep="\t", index_col=0
)
gp_res_pred = gp_res_pred.loc[gp_res_ktable.index]
gp_res_pred_sd = gp_res_pred_sd.loc[gp_res_ktable.index]
for _k in sorted(gp_res_ktable["k"].unique()):
    s = gp_res_pred.loc[gp_res_ktable[gp_res_ktable["k"] == _k].index]
    npeaks = len(s)
    s = s.loc[s.std(axis=1) > 0]
    s = s.apply(lambda r: (r - r.mean()) / r.std(), axis=1).mean(axis=0)

    (line,) = _ax.plot(s.index, s.values, marker="o", linewidth=2)

    x_last = float(s.index[-1])
    y_last = s.iloc[-1]

    if _k == 4:
        y_last -= 0.25
    if _k == 1:
        y_last += 0.125
    if _k == 2:
        y_last -= 0.125

    # colored dot
    _ax.scatter(x_last - 21.62, y_last, color=line.get_color(), s=28, zorder=5)

    # text label
    _ax.text(
        x_last - 21.5,
        y_last,
        f"k={int(_k)}, n={npeaks}",
        fontsize=9,
        va="center",
        ha="left",
    )

tick_pos = np.arange(
    len([f"{int(float(i.get_text()))}h" for i in _ax.get_xticklabels()])
)
_ax.set_xticks(tick_pos)
_ax.set_xticklabels([f"{int(float(i.get_text()))}h" for i in _ax.get_xticklabels()])
######################################################## TIME GP ########################################################
gp_res = pd.read_csv("data/cele/time_gp_gp_results.tsv", sep="\t", index_col=0)

_ax = ax[4]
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

###################################################### fit vs real #######################################################
_ax = ax[6]
specpeak = "III|13018672|13019104"
norm_counts = pd.read_table("data/cele/time_gp_counts_norm.tsv", sep="\t", index_col=0)
peak = pd.DataFrame(norm_counts.loc[specpeak])
peak.columns = ["Accessibility"]
peak["Group"] = ["Auxin" if "Auxin" in i else "EtOH" for i in peak.index]
peak["time"] = [float(i.split("_")[1].replace("h", "")) for i in peak.index]

y = gp_res_pred.loc[specpeak]
x = y.index.astype(float)
y_sd = gp_res_pred_sd.loc[specpeak]
sns.lineplot(x=x, y=y, ax=_ax, color="#d62728")
_ax.fill_between(x, y - y_sd, y + y_sd, alpha=0.2, color="#d62728")

sns.scatterplot(
    data=peak,
    x=peak["time"].astype(float),
    y="Accessibility",
    ax=_ax,
    style="Group",
    color="#d62728",
)
_ax.legend().remove()
_ax.set_title(f"{peak_label(specpeak)}, k=3")
_ax.set_xlabel("")
_ax.set_ylabel("norm. acc.")


_ax = ax[7]
specpeak = "I|8453931|8454752"
peak = pd.DataFrame(norm_counts.loc[specpeak])
peak.columns = ["Accessibility"]
peak["Group"] = ["Auxin" if "Auxin" in i else "EtOH" for i in peak.index]
peak["time"] = [float(i.split("_")[1].replace("h", "")) for i in peak.index]

y = gp_res_pred.loc[specpeak]
x = y.index.astype(float)
y_sd = gp_res_pred_sd.loc[specpeak]
sns.lineplot(x=x, y=y, ax=_ax, color="#9467bd")
_ax.fill_between(x, y - y_sd, y + y_sd, alpha=0.2, color="#9467bd")

sns.scatterplot(
    data=peak,
    x=peak["time"].astype(float),
    y="Accessibility",
    ax=_ax,
    style="Group",
    color="#9467bd",
)
_ax.legend().remove()
_ax.set_title(f"{peak_label(specpeak)}, k=4")
_ax.set_xlabel("")
_ax.set_ylabel("norm. acc.")


_ax = ax[5]
specpeak = "V|12352761|12353198"
peak = pd.DataFrame(norm_counts.loc[specpeak])
peak.columns = ["Accessibility"]
peak["Group"] = ["Auxin" if "Auxin" in i else "EtOH" for i in peak.index]
peak["time"] = [float(i.split("_")[1].replace("h", "")) for i in peak.index]

y = gp_res_pred.loc[specpeak]
x = y.index.astype(float)
y_sd = gp_res_pred_sd.loc[specpeak]
sns.lineplot(x=x, y=y, ax=_ax, color="#2ca02c")
_ax.fill_between(x, y - y_sd, y + y_sd, alpha=0.2, color="#2ca02c")

sns.scatterplot(
    data=peak,
    x=peak["time"].astype(float),
    y="Accessibility",
    ax=_ax,
    style="Group",
    color="#2ca02c",
)
_ax.legend(title="Group", frameon=True, facecolor="white", edgecolor="black")
_ax.set_title(f"{peak_label(specpeak)}, k=2")
_ax.set_xlabel("")
_ax.set_ylabel("norm. acc.")


_ax = ax[8]
# specpeak = "II|1453346|1453496"
specpeak = "X|8796385|8797386"
peak = pd.DataFrame(norm_counts.loc[specpeak])
peak.columns = ["Accessibility"]
peak["Group"] = ["Auxin" if "Auxin" in i else "EtOH" for i in peak.index]
peak["time"] = [float(i.split("_")[1].replace("h", "")) for i in peak.index]

sns.scatterplot(
    data=peak,
    x=peak["time"].astype(float),
    y="Accessibility",
    ax=_ax,
    style="Group",
    color="#7f7f7f",
)
_ax.legend().remove()
_ax.set_title(f"{peak_label(specpeak)}, n.s.")
_ax.set_xlabel("")
_ax.set_ylabel("norm. acc.")

for _ax in [ax5, ax6, ax7, ax8]:
    _ax.set_xticks(range(22, 32), labels=[f"{t}h" for t in range(22, 32)])


#################### Labels ##########################
title_font = 16

# get axes positions
pos0 = ax0.get_position()
pos2 = ax2.get_position()
pos3 = ax3.get_position()
pos4 = ax4.get_position()
pos5 = ax5.get_position()
pos6 = ax6.get_position()
pos7 = ax7.get_position()
pos8 = ax8.get_position()

# offset outside axes
x_offset = -0.1
y_offset = 0.02

# Column 1 labels (A, C, E)
fig.text(
    pos0.x0 + x_offset,
    pos0.y1 + 0.12,
    "A",
    fontsize=title_font,
    fontweight="bold",
    va="top",
    ha="left",
)
fig.text(
    pos3.x0 + x_offset,
    pos3.y1 + 0.05,
    "C",
    fontsize=title_font,
    fontweight="bold",
    va="top",
    ha="left",
)
fig.text(
    pos5.x0 + x_offset,
    pos5.y1 + 0.01,
    "E",
    fontsize=title_font,
    fontweight="bold",
    va="top",
    ha="left",
)
fig.text(
    pos7.x0 + x_offset,
    pos7.y1 - 0.04,
    "G",
    fontsize=title_font,
    fontweight="bold",
    va="top",
    ha="left",
)

# Column 2 labels (B, D, F)
fig.text(
    pos2.x0 - 0.05,
    pos2.y1 + 0.12,
    "B",
    fontsize=title_font,
    fontweight="bold",
    va="top",
    ha="left",
)
fig.text(
    pos4.x0,
    pos4.y1 + 0.05,
    "D",
    fontsize=title_font,
    fontweight="bold",
    va="top",
    ha="left",
)
fig.text(
    pos6.x0 - 0.05,
    pos6.y1,
    "F",
    fontsize=title_font,
    fontweight="bold",
    va="top",
    ha="left",
)
fig.text(
    pos8.x0 - 0.05,
    pos8.y1 - 0.04,
    "H",
    fontsize=title_font,
    fontweight="bold",
    va="top",
    ha="left",
)

Path("results").mkdir(exist_ok=True)
fig.savefig("results/fig3.png", dpi=300)
fig.savefig("results/fig3.pdf", dpi=300)
