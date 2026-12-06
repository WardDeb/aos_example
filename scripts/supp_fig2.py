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
    return benchmark_results


palette = {
    1: "#ff7f0e",
    2: "#2ca02c",
    3: "#2ca02c",
}
datasets = {"ImmGen": "immgen", "C. elegans": "cele", "ENCODE": "encode"}
benchmarks = {
    name: read_benchmarks(f"data/benchmarks/{d}") for name, d in datasets.items()
}
# shared x order: union of rules over all datasets
rule_order = (
    pd.concat(benchmarks.values())
    .sort_values(["section", "rule_name"])["rule_name"]
    .unique()
)

fig, axs = plt.subplots(
    figsize=(12, 12), nrows=3, ncols=2, sharex=True, constrained_layout=True
)
for row, (name, df) in enumerate(benchmarks.items()):
    for col, (y, ylabel) in enumerate([("runtime", "minutes"), ("memory", "MiB")]):
        ax = axs[row, col]
        sns.barplot(
            data=df,
            x="rule_name",
            hue="section",
            y=y,
            order=rule_order,
            palette=palette,
            legend=False,
            ax=ax,
        )
        ax.set_yscale("log")
        ax.set(xlabel="", ylabel=ylabel)
    total_h = df["runtime"].sum() / 60
    axs[row, 0].axhline(y=60, color="red", linestyle="--")
    axs[row, 0].set_title(f"{name} runtime (summed: {total_h:.1f} h)")
    axs[row, 1].set_title(f"{name} memory usage")

for ax in axs[-1]:
    ax.tick_params(axis="x", labelrotation=90)

Path("results/supplemental/").mkdir(exist_ok=True, parents=True)
fig.savefig("results/supplemental/supp_figure_2.png", dpi=300)
fig.savefig("results/supplemental/supp_figure_2.pdf", dpi=300)
