import shutil
from pathlib import Path

RUNS = Path("/data/manke/deboutte/aos")
DATA = Path("data")

# Destination under data/ -> source relative to the run directory.
immgen = {
    "immgen/counts.tsv": "peakset/counts.tsv",
    "immgen/fragsize.tsv": "qc/fragsize.tsv",
    "immgen/fripscores.txt": "qc/fripscores_mqc.tsv",
    "immgen/preT_vs_T_diffacc_edgeR.tsv": "twogroup/preT_vs_T/preT_vs_T_diffacc_edgeR.tsv",
    "immgen/celltype_lrt_sig_peaks_kmeans.tsv": "reduced/celltype_lrt/celltype_lrt_sig_peaks_kmeans.tsv",
    "immgen/time_diff_consensus_motifs.pfm": "motifs/time_diff/time_diff_consensus_motifs.pfm",
    "immgen/Cluster_1.txt": "footprints/plotaggregate/time_diff/Cluster_1.txt",
    "immgen/Cluster_66.txt": "footprints/plotaggregate/time_diff/Cluster_66.txt",
    "immgen/motifs/motifs.pfm": "motifs/celltype_lrt/celltype_lrt_consensus_motifs.pfm",
    "immgen/motifs/T_fimo.tsv": "footprints/fimo/preT_vs_T/T/fimo.tsv",
    "immgen/motifs/preT_fimo.tsv": "footprints/fimo/preT_vs_T/preT/fimo.tsv",
}
for name in ("acc_pred", "acc_pred_std", "counts_norm", "gp_results", "k_table", "distances_k_table"):
    immgen[f"immgen/time_diff_{name}.tsv"] = f"gp/time_diff/time_diff_{name}.tsv"
for k in range(6):
    immgen[f"immgen/motifs/k{k}.tsv"] = f"footprints/fimo/celltype_lrt/celltype_lrt_k{k}/fimo.tsv"
    immgen[f"immgen/motifs/k{k}_dist.tsv"] = (
        f"footprints/fimo/time_diff_distances/time_diff_distances_k{k}/fimo.tsv"
    )

cele = {
    "cele/counts.tsv": "peakset/counts.tsv",
    "cele/fripscores.txt": "qc/fripscores_mqc.tsv",
}
for name in ("acc_pred", "acc_pred_std", "counts_norm", "gp_results", "k_table"):
    cele[f"cele/time_gp_{name}.tsv"] = f"gp/time_gp/time_gp_{name}.tsv"
for name in ("acc_pred", "acc_pred_std", "gp_results"):
    cele[f"cele/inttest_time_gp_treatment_{name}.tsv"] = f"gp/time_gp/inttest_time_gp_treatment_{name}.tsv"

files = {dest: RUNS / "immgen_example" / src for dest, src in immgen.items()}
files |= {dest: RUNS / "cele_example" / src for dest, src in cele.items()}

# Check everything first, so a missing file doesn't leave data/ half updated.
missing = [str(src) for src in files.values() if not src.exists()]
if missing:
    raise SystemExit("Missing:\n" + "\n".join(missing))

for dest, src in files.items():
    (DATA / dest).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, DATA / dest)

# Benchmarks: replace, rule names changed between runs.
for run in ("immgen", "cele"):
    shutil.rmtree(DATA / "benchmarks" / run, ignore_errors=True)
    shutil.copytree(RUNS / f"{run}_example" / "benchmarks", DATA / "benchmarks" / run)

# Example motifs: the first 5 immgen celltype_lrt consensus motifs.
pfm = files["immgen/motifs/motifs.pfm"].read_text().split(">")[1:6]
(DATA / "example" / "motifs.pfm").write_text(">" + ">".join(pfm))
