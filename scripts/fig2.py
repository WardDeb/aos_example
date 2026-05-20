from itertools import repeat
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.gridspec import GridSpecFromSubplotSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.stats import zscore
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

fig = plt.figure(figsize=(12, 8), constrained_layout=True)
gs = fig.add_gridspec(nrows=2, ncols=6)

ax0 = fig.add_subplot(gs[0, 0:2])
ax1 = fig.add_subplot(gs[0, 2:4])
ax2 = fig.add_subplot(gs[0, 4:6])

ax3 = fig.add_subplot(gs[1, 0:3])
ax4 = fig.add_subplot(gs[1, 3:6])

ax = [ax0, ax1, ax2, ax3, ax4]

sam_2_lab = {
    "T_4_Th_rep1": "CD4",
    "preT_DN1_Th_rep2": "DN1",
    "T_DP_Th_rep2": "DP",
    "preT_DN3_Th_rep2": "DN3",
    "T_8_Th_rep1": "CD8",
    "preT_DN2b_Th_rep2": "DN2",
    "T_4_Th_rep2": "CD4",
    "preT_DN1_Th_rep1": "DN1",
    "T_DP_Th_rep1": "DP",
    "T_8_Th_rep2": "CD8",
    "preT_DN3_Th_rep1": "DN3",
    "preT_DN2b_Th_rep1": "DN2",
}

pca_colors = {
    "T_4_Th_rep1": "#1f77b4",
    "T_4_Th_rep2": "#1f77b4",
    "preT_DN1_Th_rep1": "#ff7f0e",
    "preT_DN1_Th_rep2": "#ff7f0e",
    "preT_DN2b_Th_rep1": "#2ca02c",
    "preT_DN2b_Th_rep2": "#2ca02c",
    "preT_DN3_Th_rep1": "#d62728",
    "preT_DN3_Th_rep2": "#d62728",
    "T_8_Th_rep1": "#9467bd",
    "T_8_Th_rep2": "#9467bd",
    "T_DP_Th_rep1": "#8c564b",
    "T_DP_Th_rep2": "#8c564b",
}

########################################## fragsizes ###############################################################

ax[0].set_frame_on(False)
ax[0].set_xticks([])
ax[0].set_yticks([])
ax[0].set_xlabel("")
ax[0].set_ylabel("")
ax[0].tick_params(left=False, bottom=False)
ax[0].set_title("Fragment sizes (bp)")
df = pd.read_csv("data/immgen/fragsize.tsv", sep="\t", index_col=None, comment="#")
df["Sample"] = [i.replace(".bam", "").replace("input/", "") for i in list(df["Sample"])]
reps = []
for i, r in df.iterrows():
    size = int(r["Size"])
    occ = int(r["Occurrences"])
    if size < 1000:
        for k in repeat(size, occ):
            reps.append([r["Sample"], size])
df = pd.DataFrame(reps)
df.columns = ["sample", "size"]
df.sort_values(by=["sample"], inplace=True)

samples = df["sample"].unique()
n = len(samples)

inner_gs = GridSpecFromSubplotSpec(
    nrows=n + 2, ncols=1, subplot_spec=ax[0].get_subplotspec(), hspace=-0.4
)

inner_axes = [fig.add_subplot(inner_gs[i + 2, 0]) for i in range(n)]
sns.set_theme(style="white", rc={"axes.facecolor": (0, 0, 0, 0)})
pal = sns.cubehelix_palette(n, rot=-0.25, light=0.7)

for ax_i, sample, color in zip(inner_axes, samples, pal):
    subdf = df[df["sample"] == sample]
    samplelabel = sam_2_lab[sample]

    sns.kdeplot(
        data=subdf,
        x="size",
        bw_adjust=0.5,
        fill=True,
        alpha=0.8,
        linewidth=1.5,
        color=color,
        ax=ax_i,
    )

    for v in [147, 294, 441]:
        ax_i.axvline(v, ls="--", c="red", alpha=0.3)

    ax_i.set_xlim(0, 1000)
    ax_i.set_yticks([])
    if sample != samples[-1]:
        ax_i.set_xticks([])
    ax_i.set_xlabel("")
    ax_i.set_ylabel(samplelabel, rotation=0, ha="right")

    sns.despine(ax=ax_i, left=True, bottom=True)

########################################## FRIP scores ###############################################################
ax[1].set_title("FRiP scores")
pal = sns.cubehelix_palette(10, rot=-0.25, light=0.7)
df = pd.read_csv(
    "data/immgen/fripscores.txt", sep="\t", index_col=None, header=None, comment="#"
)
df.sort_values(by=[1], inplace=True, ascending=False)
sns.barplot(
    data=df,
    x=0,
    y=1,
    hue=0,
    legend=False,
    palette=[pca_colors[sample] for sample in df[0]],
    ax=ax[1],
)
ax[1].tick_params(axis="x", labelrotation=90)
ax[1].set(xlabel="", ylabel="")
tick_positions = ax[1].get_xticks()
old_labels = ax[1].get_xticklabels()
new_labels = [sam_2_lab[sample.get_text()] for sample in old_labels]
ax[1].set_xticks(tick_positions)
ax[1].set_xticklabels(new_labels)

########################################## PCA  ###############################################################
ax[2].set_title("PCA")

counts = pd.read_csv("data/immgen/counts.tsv", sep="\t")
counts = counts.drop(columns=["#chr", "start", "end"])

norm = counts / counts.sum(axis=0) * 1e6
log = np.log1p(norm)
var = log.var(axis=1)
top_peaks = log.loc[var.sort_values(ascending=False).head(5000).index]
X = top_peaks.T
X_scaled = StandardScaler().fit_transform(X)
pca = PCA(n_components=2)
pcs = pca.fit_transform(X_scaled)

pca_df = pd.DataFrame(pcs, index=X.index, columns=["PC1", "PC2"])
pca_df["col"] = pca_df.index.map(pca_colors)
sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="col", ax=ax[2])
ax[2].legend_.remove()
pc1_var = pca.explained_variance_ratio_[0] * 100
pc2_var = pca.explained_variance_ratio_[1] * 100
ax[2].set_xlabel(f"PC1 ({pc1_var:.1f}%)")
ax[2].set_ylabel(f"PC2 ({pc2_var:.1f}%)")
ax[2].set_title("PCA")

########################################## MAplot ###############################################################

compentry = {
    "preT": {"celltype": ["preT_DN1", "preT_DN2b", "preT_DN3"]},
    "T": {"celltype": ["T4", "T8", "TDP"]},
}
fdr_cutoff = 1e-5
lfc_cutoff = 1
gr1 = list(compentry.keys())[0]
gr2 = list(compentry.keys())[1]
pal = sns.cubehelix_palette(10, rot=-0.25, light=0.7)
df = pd.read_csv("data/immgen/preT_vs_T_diffacc_edgeR.tsv", sep="\t", header=0)
sig_mask = (df["FDR"] < fdr_cutoff) & (np.abs(df["logFC"]) > lfc_cutoff)
df["sig"] = sig_mask.map({True: "S", False: "NS"})
upc = int((sig_mask & (df["logFC"] > lfc_cutoff)).sum())
downc = int((sig_mask & (df["logFC"] <= -lfc_cutoff)).sum())
sns.scatterplot(
    data=df,
    x="logCPM",
    y="logFC",
    edgecolor=None,
    s=5,
    hue="sig",
    alpha=0.5,
    palette={"NS": "#7f7f7f", "S": pal[5]},
    ax=ax[3],
)
ax[3].text(
    0.99,
    0.99,
    "{} - {} diff peaks.".format(gr2, upc),
    ha="right",
    va="top",
    transform=ax[3].transAxes,
)
ax[3].text(
    0.99,
    0.01,
    "{} - {} diff peaks.".format(gr1, downc),
    ha="right",
    va="bottom",
    transform=ax[3].transAxes,
)
ax[3].axhline(y=0, linestyle="--", linewidth=1, color="grey", alpha=0.7)
ax[3].legend_.remove()

########################################## MAplot ###############################################################

lrt = pd.read_csv("data/immgen/celltype_lrt_sig_peaks_kmeans.tsv", sep="\t")
lrt = lrt[lrt["FDR"] < 1e-10]
peaks = lrt["peak_id"]
lrt.index = peaks

counts = pd.read_csv("data/immgen/counts.tsv", sep="\t")
counts.index = (
    counts["#chr"].astype(str)
    + "|"
    + counts["start"].astype(str)
    + "|"
    + counts["end"].astype(str)
)
counts = counts.drop(columns=["#chr", "start", "end"])
libsize = counts.sum(axis=0)
norm = counts / libsize * 1e6
# Log transform
log = np.log1p(norm)
log = log.loc[peaks]
cg = sns.clustermap(
    log,
    method="average",
    metric="euclidean",
    z_score=0,
    cmap="vlag",
    yticklabels=False,
    xticklabels=False,
)
log_clustered = cg.data2d
col_order = cg.dendrogram_col.reordered_ind
row_order = cg.dendrogram_row.reordered_ind
new_xticklabels = log.columns[col_order]
clusters = lrt.iloc[row_order]["k"]
plt.close(cg.fig)
sns.heatmap(
    log_clustered,
    cmap="vlag",
    yticklabels=False,
    xticklabels=[
        i.replace("preT_", "")
        .replace("T_DP", "DP")
        .replace("T_", "CD")
        .replace("b", "")
        .split("_")[0]
        for i in new_xticklabels
    ],
    ax=ax[4],
)
col_colors_rgb = np.array(
    [to_rgb(c) for c in [pca_colors[c] for c in new_xticklabels]]
).reshape(1, -1, 3)
ax_col = inset_axes(ax[4], width="100%", height="3%", loc="upper left", borderpad=0.5)
ax_col.imshow(col_colors_rgb, aspect="auto")
ax_col.set_xticks([])
ax_col.set_yticks([])
ax_col.set_frame_on(False)

kcolors = {
    0: (255, 127, 14),  # Orange
    1: (44, 160, 44),  # Green
    2: (214, 39, 40),  # Red
    3: (148, 103, 189),  # Purple
    4: (140, 86, 75),  # Brown
}
kcolors_rgb = np.array([np.array(kcolors[int(c)]) / 255 for c in clusters]).reshape(
    -1, 1, 3
)
# Row colorbar
ax_row = inset_axes(ax[4], width="3%", height="100%", loc="lower left", borderpad=0.5)
ax_row.imshow(kcolors_rgb, aspect="auto")
ax_row.set_xticks([])
ax_row.set_yticks([])
ax_row.set_frame_on(False)

## LABELS ##
title_font = mpl.rcParams["axes.titlesize"]
for i, label in enumerate(["A", "B", "C", "D", "E"]):
    ax[i].text(
        -0.08,
        1.08,
        label,
        transform=ax[i].transAxes,
        fontsize=title_font,
        fontweight="bold",
        va="top",
        ha="left",
    )

Path("results").mkdir(exist_ok=True)
fig.savefig("results/fig2.png", dpi=300)
fig.savefig("results/fig2.pdf", dpi=300)
