import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from gimmemotifs.motif import read_motifs
from matplotlib.gridspec import GridSpecFromSubplotSpec
from scipy.cluster.hierarchy import leaves_list, linkage

preT = pd.read_table("data/immgen/motifs/preT_fimo.tsv", sep="\t", comment="#")
T = pd.read_table("data/immgen/motifs/T_fimo.tsv", sep="\t", comment="#")
pfm = "data/immgen/motifs/motifs.pfm"
sd_cutoff = 0.1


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
motdf = motdf.sub(motdf.mean(axis=1), axis=0)

linkage_matrix = linkage(motdf, method="average")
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
gs = fig.add_gridspec(len(pfms), 4)
for i, mot in enumerate(motdf.index):
    mot = motdic[mot]
    # Visualize motif
    _x = fig.add_subplot(gs[i, 0:2])
    pfms[mot].plot_logo(ax=_x, title=False, ylabel=True)
    _x.set_axis_off()

ax_hm = fig.add_subplot(gs[0:, 2:4], frameon=False)
cax = ax_hm.imshow(motdf.values, aspect="auto", cmap="Reds", origin="upper")

ax_hm.set_yticks(np.arange(len(motdf.index)))
ax_hm.set_yticklabels(motdf.index)
ax_hm.set_xticks(np.arange(len(motdf.columns)))
ax_hm.set_xticklabels(motdf.columns)

cbar = fig.colorbar(cax, ax=ax_hm)
cbar.set_label("Relative motif density")
Path("results/supplemental/").mkdir(exist_ok=True, parents=True)
fig.savefig("results/supplemental/supp_figure_6.png", dpi=300)
fig.savefig("results/supplemental/supp_figure_6.pdf", dpi=300)
