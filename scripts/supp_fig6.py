import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tomllib
from gimmemotifs.motif import read_motifs
from scipy.cluster.hierarchy import leaves_list, linkage

with open("parameters.toml", "rb") as f:
    params = tomllib.load(f)
    sd_cutoff = params["sd_cutoff"]
    motif_labels = params["motif_labels"]

preT = pd.read_table("data/immgen/motifs/preT_fimo.tsv", sep="\t", comment="#")
T = pd.read_table("data/immgen/motifs/T_fimo.tsv", sep="\t", comment="#")
pfm = "data/immgen/motifs/motifs.pfm"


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


# motif scores
motdf = motscores([preT, T], ["preT", "T"])
motdf = pd.DataFrame(motdf)
motdf = motdf[motdf.std(axis=1) > sd_cutoff]
# motdf = motdf.sub(motdf.mean(axis=1), axis=0)

linkage_matrix = linkage(motdf, method="average", metric="correlation")
clustered_indices = leaves_list(linkage_matrix)
motdf = motdf.iloc[clustered_indices]

# motif mapping
MOI = list(motdf.index)
tdf = pd.concat([preT, T])[["motif_id", "motif_alt_id"]].drop_duplicates()
tdf = tdf[tdf["motif_alt_id"].isin(MOI)]
motdic = tdf.set_index("motif_alt_id")["motif_id"].to_dict()

# plot
fig, axs = plt.subplots(figsize=(8, 8), constrained_layout=True)

pfms = dict([(m.id, m) for m in read_motifs(pfm) if m.id in motdic.values()])

axs.set_axis_off()
gs = fig.add_gridspec(len(pfms), 5, width_ratios=[1.5, 1, 1, 1, 0.6])
for i, mot in enumerate(motdf.index):
    mot = motdic[mot]
    # Visualize motif
    _x = fig.add_subplot(gs[i, 0:2])
    pfms[mot].plot_logo(ax=_x, title=False, ylabel=True)
    _x.set_axis_off()


ax_hm = fig.add_subplot(gs[0:, 2:4], frameon=True)
cax = ax_hm.imshow(motdf.values, aspect="auto", cmap="Reds", origin="upper")
ax_hm.set_yticks(np.arange(len(motdf.index)))
ax_hm.set_yticklabels(motdf.index)
yticklabels = ax_hm.set_yticklabels(motdf.index)
for lab in yticklabels:
    if lab.get_text() in motif_labels:
        lab.set_color("red")

ax_hm.set_xticks(np.arange(len(motdf.columns)))
ax_hm.set_xticklabels(motdf.columns)
cbar1 = fig.colorbar(cax, ax=ax_hm, orientation="vertical", fraction=0.045, pad=0.05)
cbar1.set_label("motif density/kb")

ratio = np.log2(motdf["T"] / motdf["preT"]).to_frame().values

ax_hm_ratio = fig.add_subplot(gs[0:, 4], frameon=True)
cax2 = ax_hm_ratio.imshow(
    ratio,
    aspect="auto",
    cmap="vlag",
    origin="upper",
)
ax_hm_ratio.set_xticks([0])
ax_hm_ratio.set_xticklabels(["log2(T/preT)"])
ax_hm_ratio.set_yticklabels([])
ax_hm_ratio.set_yticks([])
cbar2 = fig.colorbar(
    cax2, ax=ax_hm_ratio, orientation="vertical", fraction=0.12, pad=0.05
)
cbar2.set_label("log2(T/preT)")


Path("results/supplemental/").mkdir(exist_ok=True, parents=True)
fig.savefig("results/supplemental/supp_figure_6.png", dpi=300)
fig.savefig("results/supplemental/supp_figure_6.pdf", dpi=300)
