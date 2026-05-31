import fractions
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tomllib
from gimmemotifs.motif import read_motifs
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpecFromSubplotSpec
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage

with open("parameters.toml", "rb") as f:
    params = tomllib.load(f)
    kcolors = params["lrt_kcolors"]
    klabels = params["distance_kname"]
    pca_colors = params["immgen_pca_colors"]
    padj_cutoff = params["lrt_padj_cutoff"]
    motif_labels = params["motif_labels_dists"]


def len_from_peakstr(series):
    peakl = 0
    for peak in series:
        chrom, start, end = re.split(r"[:,-]", peak)
        peakl += int(end) - int(start)
    return peakl


def motscores(dfs, labels):
    mots = list(dfs[0]["motif_alt_id"].unique())
    motdic = {}
    for df, label in zip(dfs, labels):
        peaklen = len_from_peakstr(list(df["sequence_name"].unique()))
        motdic[label] = {}
        for mot in mots:
            motdic[label][mot] = (len(df[df["motif_alt_id"] == mot]) / peaklen) * 1000
    return motdic


k0 = pd.read_table("data/immgen/motifs/k0_dist.tsv", sep="\t", comment="#")
k1 = pd.read_table("data/immgen/motifs/k1_dist.tsv", sep="\t", comment="#")
k2 = pd.read_table("data/immgen/motifs/k2_dist.tsv", sep="\t", comment="#")
k3 = pd.read_table("data/immgen/motifs/k3_dist.tsv", sep="\t", comment="#")
k4 = pd.read_table("data/immgen/motifs/k4_dist.tsv", sep="\t", comment="#")
k5 = pd.read_table("data/immgen/motifs/k5_dist.tsv", sep="\t", comment="#")

dist_k = pd.read_csv(
    "data/immgen/time_diff_distances_k_table.tsv", sep="\t", index_col=0
)
peaks = list(dist_k.index)

counts = pd.read_csv("data/immgen/counts.tsv", sep="\t")
counts.index = (
    counts["#chr"].astype(str)
    + "|"
    + counts["start"].astype(str)
    + "|"
    + counts["end"].astype(str)
)
counts = counts.drop(columns=["#chr", "start", "end"])
pfm = "data/immgen/motifs/motifs.pfm"


fig = plt.figure(figsize=(15, 10), constrained_layout=False)
gs = fig.add_gridspec(nrows=4, ncols=5, width_ratios=[1, 0.1, 1, 1, 1])
ax0 = fig.add_subplot(gs[1:3, 0])
ax1 = fig.add_subplot(gs[0:4, 2:5])
ax = [ax0, ax1]

# Transform counts
libsize = counts.sum(axis=0)
norm = counts / libsize * 1e6
# Log transform
log = np.log1p(norm)
log = log.loc[peaks]

cluster_avgs = []
ks = sorted(dist_k["k"].unique())
for k in ks:
    tdf = log.loc[dist_k[dist_k["k"] == k].index]
    cluster_avgs.append(
        tdf.sub(tdf.mean(axis=1), axis=0).div(tdf.std(axis=1), axis=0).mean(axis=0)
    )
cluster_avgs = pd.concat(cluster_avgs, axis=1).T
# sample order
cluster_avgs = cluster_avgs[pca_colors.keys()]
cluster_avgs.index = [f"k{k}" for k in ks]
sns.heatmap(
    cluster_avgs,
    ax=ax[0],
    cmap="vlag",
    center=0,
    cbar_kws={"fraction": 0.05, "pad": 0.01, "label": "Zscore(accessibility)"},
)
ax[0].set_xticklabels(
    [
        i.replace("preT_", "")
        .replace("T_DP", "DP")
        .replace("T_", "CD")
        .replace("b", "")
        .split("_")[0]
        for i in cluster_avgs.columns
    ]
)
ax[0].set_title("Accessibility scores per cluster", pad=30)
divider = make_axes_locatable(ax[0])
col_colors_rgb = np.array(
    [to_rgb(c) for c in [pca_colors[c] for c in cluster_avgs.columns]]
).reshape(1, -1, 3)
ax_col = divider.append_axes("top", size="5%", pad=0.05)
ax_col.imshow(col_colors_rgb, aspect="auto")
ax_col.set_xticks([])
ax_col.set_yticks([])
ax_col.set_frame_on(False)


# motif scores
motdf = motscores([k0, k1, k2, k3, k4, k5], ["k0", "k1", "k2", "k3", "k4", "k5"])
motdf = pd.DataFrame(motdf)
motdf = motdf[motdf.std(axis=1) > 0.1]
# Z score
motdf = motdf.sub(motdf.mean(axis=1), axis=0).div(motdf.std(axis=1), axis=0)
# Centering only (similar to two-group)
# motdf = motdf.sub(motdf.mean(axis=1), axis=0)
linkage_matrix = linkage(motdf, method="average", metric="correlation")
clustered_indices = leaves_list(linkage_matrix)
linkage_matrix_samples = linkage(motdf.T, method="average", metric="correlation")
clustered_samples = leaves_list(linkage_matrix_samples)
motdf = motdf.iloc[clustered_indices]
motdf = motdf.iloc[:, clustered_samples]
# motif mapping
MOI = list(motdf.index)
tdf = pd.concat([k0, k1, k2, k3, k4, k5])[
    ["motif_id", "motif_alt_id"]
].drop_duplicates()
tdf = tdf[tdf["motif_alt_id"].isin(MOI)]
motdic = tdf.set_index("motif_alt_id")["motif_id"].to_dict()

# plot
pfms = dict([(m.id, m) for m in read_motifs(pfm) if m.id in motdic.values()])

axs = ax[1]
axs.set_axis_off()

# Wiggle enough room for motif plots
inner_gs = GridSpecFromSubplotSpec(
    len(pfms),
    5,
    subplot_spec=axs.get_subplotspec(),
    wspace=0.05,
    hspace=0.05,
    width_ratios=[1, 1, 1.6, 1, 1],
)

for i, mot in enumerate(motdf.index):
    mot = motdic[mot]
    _x = fig.add_subplot(inner_gs[i, 0:2])
    pfms[mot].plot_logo(ax=_x, title=False, ylabel=True)
    _x.set_axis_off()

ax_hm = fig.add_subplot(inner_gs[:, 3:5], frameon=True)
cax_im = ax_hm.imshow(motdf.values, aspect="auto", cmap="vlag", origin="upper")


ax_hm.set_yticks(np.arange(len(motdf.index)))
ax_hm.set_yticklabels(motdf.index)
yticklabels = ax_hm.set_yticklabels(motdf.index)
for lab in yticklabels:
    if lab.get_text() in motif_labels:
        lab.set_color("red")

ax_hm.set_xticks(np.arange(len(motdf.columns)))
ax_hm.set_xticklabels(motdf.columns)

ax_top = ax_hm.twiny()
ax_top.set_xlim(ax_hm.get_xlim())
ax_top.set_xticks(ax_hm.get_xticks())
ax_top.set_xticklabels(
    [klabels[i[-1]] for i in motdf.columns],
    rotation=45,
    ha="left",
    rotation_mode="anchor",
)
ax_top.xaxis.set_ticks_position("top")
ax_top.xaxis.set_label_position("top")
ax_top.spines["bottom"].set_visible(False)


cbar = fig.colorbar(cax_im, ax=ax_hm, orientation="vertical", fraction=0.05, pad=0.05)
cbar.set_label("Zscore(motif densitiy)")

Path("results/supplemental/").mkdir(exist_ok=True, parents=True)
fig.savefig("results/supplemental/supp_figure_10.png", dpi=300)
fig.savefig("results/supplemental/supp_figure_10.pdf", dpi=300)
