import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from itertools import repeat
from matplotlib.gridspec import GridSpecFromSubplotSpec
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.stats import zscore
import numpy as np
import matplotlib as mpl
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.colors import to_rgb
from matplotlib.colors import LinearSegmentedColormap
from sklearn.cluster import KMeans
import matplotlib.patches as mpatches
from pathlib import Path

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
_ax.set_title('GP differentiation')
_ax.set_ylabel('Z score mean pred. acc.')
gp_res_ktable = pd.read_csv(
    'data/immgen/time_diff_k_table.tsv',
    sep='\t',
    index_col=0
)
gp_res_pred = pd.read_csv(
    'data/immgen/time_diff_acc_pred.tsv',
    sep='\t',
    index_col=0
)
gp_res_pred_sd = pd.read_csv(
    'data/immgen/time_diff_acc_pred_std.tsv',
    sep='\t',
    index_col=0
)
gp_res_pred = gp_res_pred.loc[gp_res_ktable.index]
gp_res_pred_sd = gp_res_pred_sd.loc[gp_res_ktable.index]
for _k in sorted(gp_res_ktable['k'].unique()):
    s = gp_res_pred.loc[gp_res_ktable[gp_res_ktable['k'] == _k].index]
    npeaks = len(s)
    s = s.loc[s.std(axis=1) > 0]
    s = s.apply(lambda r: (r - r.mean()) / r.std(), axis=1).mean(axis=0)

    line, = _ax.plot(s.index, s.values, marker='o', linewidth=2)
    y_last = s.iloc[-1]
    x_last = len(s.index) - 0.85
        
    # colored dot
    _ax.scatter(
        x_last, y_last,
        color=line.get_color(),
        s=28,
        zorder=5
    )

    # text label
    _ax.text(
        x_last + 0.05, y_last,
        f'k={int(_k)}, n={npeaks}',
        fontsize=9, va='center', ha='left'
    )
_ax.set_xlim(-0.5, len(s.index))
_ax.set_ylim(-2.5, 2.5)

_labels = [l.get_text() for l in _ax.get_xticklabels()]
_labels = [l.replace("preT_", "").replace("2b", "2").replace("T4", "CD4") for l in _labels]
_ax.set_xticklabels(_labels)
################################ p-value ################################
_ax = ax[1]
gp_res = pd.read_csv(
    'data/immgen/time_diff_gp_results.tsv',
    sep='\t',
    index_col=0
)

sns.kdeplot(
    data=gp_res,
    x='p_value',
    ax=_ax,
    common_norm=True
)
_ax.axvline(0.01, ls='--', c='red', alpha=0.3)
_ax.set_xlabel("p-value")


############################### k2 #################################
_ax=ax[2]
specpeak = '16|87422191|87422563'
norm_counts = pd.read_table('data/immgen/time_diff_counts_norm.tsv', sep='\t', index_col=0)
peak = pd.DataFrame(norm_counts.loc[specpeak])
peak.columns=['Accessibility']
peak['time'] = [i.replace("_Th_rep1", "").replace("_Th_rep2", "").replace("_4", "4").replace("_DP", "DP") for i in peak.index]
y = gp_res_pred.loc[specpeak]
x = y.index
y_sd = gp_res_pred_sd.loc[specpeak]
sns.lineplot(x=x, y=y, ax=_ax, color='#2ca02c')
_ax.fill_between(
    x,
    y - y_sd,
    y + y_sd,
    alpha=0.2,
    color='#2ca02c'
)
sns.scatterplot(
    data=peak,
    x=peak['time'],
    y='Accessibility',
    ax=_ax,
    color='#2ca02c'
)
_ax.legend().remove()
_ax.set_title("k=2")
_ax.set_xlabel("")
_labels = [l.get_text() for l in _ax.get_xticklabels()]
_labels = [l.replace("preT_", "").replace("2b", "2").replace("T4", "CD4") for l in _labels]
_ax.set_xticklabels(_labels)
############################### k3 #################################
_ax=ax[3]
specpeak = '2|13137240|13137643'
peak = pd.DataFrame(norm_counts.loc[specpeak])
peak.columns=['Accessibility']
peak['time'] = [i.replace("_Th_rep1", "").replace("_Th_rep2", "").replace("_4", "4").replace("_DP", "DP") for i in peak.index]
y = gp_res_pred.loc[specpeak]
x = y.index
y_sd = gp_res_pred_sd.loc[specpeak]
sns.lineplot(x=x, y=y, ax=_ax, color='#d62728')
_ax.fill_between(
    x,
    y - y_sd,
    y + y_sd,
    alpha=0.2,
    color='#d62728'
)
sns.scatterplot(
    data=peak,
    x=peak['time'],
    y='Accessibility',
    ax=_ax,
    color='#d62728'
)
_ax.legend().remove()
_ax.set_title("k=3")
_ax.set_xlabel("")
_labels = [l.get_text() for l in _ax.get_xticklabels()]
_labels = [l.replace("preT_", "").replace("2b", "2").replace("T4", "CD4") for l in _labels]
_ax.set_xticklabels(_labels)
########################## distances #################################
_ax = ax[4]
distances = pd.read_table(
    "data/immgen/time_diff_distances.tsv",
    sep="\t",
    index_col=0
)

distances = distances.loc[gp_res[gp_res["FDR"] < 0.01].index].copy()

x_labels = [
    "preT_DN1-preT_DN2b",
    "preT_DN2b-preT_DN3",
    "preT_DN3-TDP",
    "TDP-T4"
]

kmeans = KMeans(n_clusters=4, random_state=0)
distances["cluster"] = kmeans.fit_predict(distances[x_labels])
distances = distances.sort_values('cluster')
distancesm = distances.melt(id_vars='cluster')
sns.boxplot(
    data=distancesm,
    x='variable',
    y='value',
    hue='cluster',
    ax=_ax,
    showfliers=False
)
_ax.legend(
    title="Cluster",
    frameon=True,
    facecolor="white",
    edgecolor="black"
)
_ax.set_xlim(-0.5,4.5)
_ax.tick_params(axis='x', labelrotation=90)
_ax.set_xlabel("")
_ax.set_ylabel("pseudodistance")
_ax.set_title("Relative distances")
_labels = [l.get_text() for l in _ax.get_xticklabels()]
_labels = [l.replace("preT_", "").replace("2b", "2").replace("T4", "CD4") for l in _labels]
_ax.set_xticklabels(_labels)
############################### cluster0 #################################
_ax=ax[5]
distancepeaks = gp_res_pred.loc[distances[distances['cluster'] == 0].index]
zscores = pd.DataFrame(zscore(distancepeaks, axis=1))
zscores.columns = distancepeaks.columns
zscores.index = distancepeaks.index
tdf = zscores.mean(axis=0)
linecols = list(gp_res_ktable.loc[zscores.index]['k'].map(
    {
        0: '#1f77b4',
        1: '#ff7f0e',
        2: '#2ca02c',
        3: '#d62728',
        4: '#9467bd',
        5: '#8c564b',
    }
))

for i, (idx, row) in enumerate(zscores.iterrows()):
    _ax.plot(zscores.columns, row.values, alpha=0.05, color=linecols[i])
_ax.set_title("distance cluster 0 (DN1-DN2)")
_labels = [l.get_text() for l in _ax.get_xticklabels()]
_labels = [l.replace("preT_", "").replace("2b", "2").replace("T4", "CD4") for l in _labels]
_ax.set_xticklabels(_labels)
_ax.set_ylabel('Z score mean pred. acc.')
#################### Labels ##########################
title_font = 16

# get axes positions
pos0 = ax0.get_position()
pos1 = ax1.get_position()
pos2 = ax2.get_position()
pos3 = ax3.get_position()
pos4 = ax4.get_position()
pos5 = ax5.get_position()

# offset outside axes
x_offset = -0.1
y_offset = 0.02

# Column 1 labels (A, C, E)
fig.text(pos0.x0 + x_offset + 0.02, pos0.y1 + 0.12, 'A', fontsize=title_font, fontweight='bold', va='top', ha='left')
fig.text(pos2.x0 + x_offset + 0.02, pos2.y1 + 0.06, 'C', fontsize=title_font, fontweight='bold', va='top', ha='left')
fig.text(pos4.x0 + x_offset + 0.02, pos5.y1+0.01, 'E', fontsize=title_font, fontweight='bold', va='top', ha='left')

# Column 2 labels (B, D, F)
fig.text(pos1.x0+ 0.06, pos1.y1 + 0.12, 'B', fontsize=title_font, fontweight='bold', va='top', ha='left')
fig.text(pos3.x0 + 0.02, pos3.y1 + 0.06, 'D', fontsize=title_font, fontweight='bold', va='top', ha='left')
fig.text(pos5.x0 + 0.02, pos5.y1+0.01, 'F', fontsize=title_font, fontweight='bold', va='top', ha='left')

Path('results').mkdir(exist_ok=True)
fig.savefig('results/fig4.png', dpi=300)
fig.savefig('results/fig4.pdf', dpi=300)