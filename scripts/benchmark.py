import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

def read_benchmarks(_path):
    rule_renames = {
        'alSieve': 'alignmentSieve',
        'bamIx': 'index bamfile',
        'bamtobed': 'bam to bed',
        'bigwigs': 'generate bigwig',
        'countmatrix': 'generate countmatrix',
        'fragsize': 'calculate fragmentsizes',
        'fripcombine': 'combine fripscores',
        'frips': 'calculate fripscores',
        'ixSieve': 'index sieved bamfile',
        'ixStat': 'stats from index',
        'lnBams': 'softlink bamfiles',
        'mergeixStat': 'merge index stats',
        'mergesieve': 'merge sieved bamfiles',
        'multibigwigsum': 'bigwigs to matrix',
        'peakbounds': 'verify peaks',
        'peakmerg': 'merge peaks',
        'peaks': 'call peaks',
        'plotPCA': 'plot PCA',
        'plotfragsize': 'plot fragmentsizes',
        'plotfrip': 'plot fripscores',
        'plotixs': 'plot index stats',
        'plotsieve': 'plot sieve stats',
        'scalefactors': 'calculate scalefactor',
        'uropa': 'annotate peaks',
        'gp': 'Gaussian process',
        'gp-interaction': 'Gaussian process - int',
        'gp-interaction-postprocess': 'Gaussian process postprocessing',
        'gp-postprocess': 'Gaussian process postprocessing',
        'lrt': 'likelihood-ratio test',
        'lrt-bedfiles': 'generate lrt bedfiles',
        'lrt-heatmap': 'plot lrt heatmap',
        'twogroup': 'two-group analysis',
        'twogroup-bedfiles': 'generate two-group bedfiles',
        'twogroup-heatmap': 'plot two-group heatmap',
        'twogroup-maplot': 'plot two-group maplot',
        'ame': 'run motif enrichment analysis',
        'bed2fna': 'convert bed to fasta',
        'clustermotifs': 'cluster motifs',
        'collate-sigresults': 'combine significant motifs',
        'fimo-footprints': 'search footprint motifs',
        'plot-aggregate': 'plot motif aggregates',
        'plotame': 'plot motif enrichment',
        'subsample-bams': 'subsample bamfiles',
        'tobias-ataccorrect': 'correct ATAC signal',
        'tobias-scorebigwig': 'score bigwig files'
    }
    
    benchlis = []
    for file in [i for i in Path(_path).glob('*txt')]:
        rule_part = int(file.name.split('_')[0])
        rule_name = file.name.split('_')[1].replace('.txt', '')
        a = pd.read_table(file)
        benchlis.append(
            [file.name, rule_part, rule_name, a.iloc[0]['s']/60, a.iloc[0]['max_rss']]
        )
    benchmark_results = pd.DataFrame(benchlis)
    benchmark_results.columns = ['rule', 'section', 'rule_name', 'runtime', 'memory']
    for i in benchmark_results['rule_name']:
        if i not in rule_renames:
            print(i)
    benchmark_results['rule_name'] = benchmark_results['rule_name'].map(rule_renames)
    benchmark_results = benchmark_results.sort_values(
        ['section', 'rule_name'],
        ascending=[True, True]
    )
    
    rule_order = benchmark_results['rule_name'].unique()
    
    benchmark_results['rule_name'] = pd.Categorical(
        benchmark_results['rule_name'],
        categories=rule_order,
        ordered=True
    )
    return benchmark_results

fig ,axs = plt.subplots(figsize=(12,8), nrows=2, ncols=2, constrained_layout=True)
palette = {
            1: '#ff7f0e',
                2: '#2ca02c',
                    3: '#2ca02c',
                    }

immgen_benchmarks = read_benchmarks('/data/manke/deboutte/aos/benchmark/immgen/benchmarks/')

ax=axs[0,0]
sns.barplot(
            data=immgen_benchmarks,
                x='rule_name',
                    hue='section',
                        y='runtime',
                            ax=ax,
                                palette=palette
                                )
ax.set_yscale("log")
ax.set_xticklabels([])
ax.set_xlabel("")
ax.set_ylabel("log(seconds)")
ax.get_legend().remove()
ax.set_title("Runtime")
ax=axs[0,1]
sns.barplot(
            data=immgen_benchmarks,
                x='rule_name',
                    hue='section',
                        y='memory',
                            ax=ax,
                                palette=palette
                                )
ax.set_yscale("log")
ax.set_xticklabels([])
ax.set_xlabel("")
ax.set_ylabel("log(MiB)")
ax.get_legend().remove()
ax.set_title("")
# CELE
cele_benchmarks = read_benchmarks('/data/manke/deboutte/aos/benchmark/cele/benchmarks/')

ax=axs[1,0]
sns.barplot(
            data=cele_benchmarks,
                x='rule_name',
                    hue='section',
                        y='runtime',
                            ax=ax,
                                palette=palette
                                )
ax.set_yscale("log")
ax.set_xticklabels(ax.get_xticklabels(), rotation=90)
ax.set_xlabel("")
ax.set_ylabel("Runtime (log(seconds))")
ax.get_legend().remove()
ax=axs[1,1]
sns.barplot(
            data=cele_benchmarks,
                x='rule_name',
                    hue='section',
                        y='memory',
                            ax=ax,
                                palette=palette
                                )
ax.set_yscale("log")
ax.set_xticklabels(ax.get_xticklabels(), rotation=90)
ax.set_xlabel("")
ax.set_ylabel("Memory usage")
ax.get_legend().remove()

Path("results/").mkdir(exist_ok=True)
fig.savefig('results/benchmark.png', dpi=300)
fig.savefig('results/benchmark.pdf', dpi=300)
