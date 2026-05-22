from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import tomllib

with open("parameters.toml", "rb") as f:
    params = tomllib.load(f)
    rule_renames = params["rule_renames"]


def read_benchmarks(_path):
    benchlis = []
    for file in [i for i in Path(_path).glob("*txt")]:
        rule_part = int(file.name.split("_")[0])
        rule_name = file.name.split("_")[1].replace(".txt", "")
        a = pd.read_table(file)
        benchlis.append(
            [file.name, rule_part, rule_name, a.iloc[0]["s"] / 60, a.iloc[0]["max_rss"]]
        )
    benchmark_results = pd.DataFrame(benchlis)
    benchmark_results.columns = ["rule", "section", "rule_name", "runtime", "memory"]
    for i in benchmark_results["rule_name"]:
        if i not in rule_renames:
            print(i)
    benchmark_results["rule_name"] = benchmark_results["rule_name"].map(rule_renames)
    benchmark_results = benchmark_results.sort_values(
        ["section", "rule_name"], ascending=[True, True]
    )

    rule_order = benchmark_results["rule_name"].unique()

    benchmark_results["rule_name"] = pd.Categorical(
        benchmark_results["rule_name"], categories=rule_order, ordered=True
    )
    return benchmark_results


fig, axs = plt.subplots(figsize=(12, 8), nrows=2, ncols=2, constrained_layout=True)
palette = {
    1: "#ff7f0e",
    2: "#2ca02c",
    3: "#2ca02c",
}

immgen_benchmarks = read_benchmarks("data/benchmarks/immgen")

ax = axs[0, 0]
sns.barplot(
    data=immgen_benchmarks,
    x="rule_name",
    hue="section",
    y="runtime",
    ax=ax,
    palette=palette,
)
ax.set_yscale("log")
ax.set_xticklabels([])
ax.set_xlabel("")
ax.set_ylabel("minutes")
ax.get_legend().remove()
ax.set_title("Runtime")
ax.axhline(y=60, color="red", linestyle="--")


ax = axs[0, 1]
sns.barplot(
    data=immgen_benchmarks,
    x="rule_name",
    hue="section",
    y="memory",
    ax=ax,
    palette=palette,
)
ax.set_yscale("log")
ax.set_xticklabels([])
ax.set_xlabel("")
ax.set_ylabel("MiB")
ax.get_legend().remove()
ax.set_title("Memory usage")

# CELE
cele_benchmarks = read_benchmarks("data/benchmarks/cele")

ax = axs[1, 0]
sns.barplot(
    data=cele_benchmarks,
    x="rule_name",
    hue="section",
    y="runtime",
    ax=ax,
    palette=palette,
)
ax.set_yscale("log")
tick_positions = ax.get_xticks()
tick_labels = ax.get_xticklabels()
ax.set_xticks(tick_positions)
ax.set_xticklabels(tick_labels, rotation=90)
ax.set_xlabel("")
ax.set_ylabel("minutes")
ax.get_legend().remove()
ax.axhline(y=60, color="red", linestyle="--")

ax = axs[1, 1]
sns.barplot(
    data=cele_benchmarks,
    x="rule_name",
    hue="section",
    y="memory",
    ax=ax,
    palette=palette,
)
ax.set_yscale("log")
tick_positions = ax.get_xticks()
tick_labels = ax.get_xticklabels()
ax.set_xticks(tick_positions)
ax.set_xticklabels(tick_labels, rotation=90)

ax.set_xlabel("")
ax.set_ylabel("MiB")
ax.get_legend().remove()

Path("results/supplemental/").mkdir(exist_ok=True, parents=True)
fig.savefig("results/supplemental/supp_figure_2.png", dpi=300)
fig.savefig("results/supplemental/supp_figure_2.pdf", dpi=300)
