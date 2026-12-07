"""Figures and readable tables use newly recomputed metrics, never references."""

from .io import csv_read

NAMES = {
    "mohri_frequency_plus_gpt_4omini_fixed4": "CF / 4o-mini",
    "sts_large_qa_t07": "STS + CF",
    "nli_claim_oneway": "NLI + CF",
    "jiang_closeness": "Graph + CP",
}


def render(output):
    """Render figures and readable tables from this run's computed CSVs.

    仅读取output下的重算结果，不读results/reference。三个图分别对应目标/筛题、
    ConU校准量、组合效用；PNG用于预览、PDF用于矢量展示。
    误差条是重复校准选择的SD；0.8/0.9连线不表示测量过连续目标扫描。
    需要all实验的完整输出，单跑一个实验后不能直接生成全部三图。
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    colors = ["#2871A8", "#CA8532", "#34856D", "#8063A8"]
    conu, cf, combo = [
        csv_read(output / n)
        for n in ["conu_main.csv", "cf_calibration.csv", "combination_main.csv"]
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.1, 2.8), layout="constrained")
    for v, name, color in zip(
        ["demo_normalized", "legacy_paper_supplement", "paper_full_strict_qa"],
        ["Demo", "STS full", "Strict full"],
        colors,
    ):
        rows = sorted(
            [r for r in conu if r["variant"] == v and r["population"] == "eligible"],
            key=lambda r: -float(r["alpha"]),
        )
        axes[0].plot(
            [float(r["raw_apss"]) for r in rows],
            [100 * float(r["coverage"]) for r in rows],
            "-o",
            color=color,
            label=name,
        )
    axes[0].set(
        xlabel="Retained positions", ylabel="Coverage (%)", title="Answer sets expand"
    )
    axes[0].legend(fontsize=7)
    for field, name, color in zip(
        ["all_correct_rate", "retention_micro", "empty_rate"],
        ["Acceptable-all", "Retention", "Empty"],
        colors,
    ):
        rows = sorted(
            [r for r in cf if int(r["n_calibration"]) == 25],
            key=lambda r: -float(r["alpha"]),
        )
        axes[1].plot(
            [80, 90],
            [100 * float(r[field + "_mean"]) for r in rows],
            "-o",
            color=color,
            label=name,
        )
    axes[1].set(
        xlabel="Target (%)",
        ylabel="Rate (%)",
        xticks=[80, 90],
        title="Claim content contracts",
    )
    axes[1].legend(fontsize=7)
    variants = ["demo_normalized", "legacy_paper_supplement", "paper_full_strict_qa"]
    x = np.arange(3)
    for offset, pop, color, name in [
        (-0.17, "eligible", colors[0], "Eligible"),
        (0.17, "unfiltered", "#A7BCCB", "Restored"),
    ]:
        rr = [
            next(
                r
                for r in conu
                if r["variant"] == v
                and r["population"] == pop
                and float(r["alpha"]) == 0.1
            )
            for v in variants
        ]
        axes[2].bar(
            x + offset,
            [100 * float(r["coverage"]) for r in rr],
            0.34,
            color=color,
            label=name,
        )
    axes[2].set(
        xticks=x,
        xticklabels=["Demo", "STS", "Strict"],
        ylabel="Coverage (%)",
        title="Selection effect",
    )
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
    for ext in ["pdf", "png"]:
        fig.savefig(
            figures / f"targets_and_selection.{ext}", dpi=200, bbox_inches="tight"
        )
    plt.close(fig)
    cal = csv_read(output / "conu_calibration.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.1, 2.8), layout="constrained")
    for ax, field, label, scale in zip(
        axes,
        ["coverage", "raw_apss", "unique_text_apss"],
        ["Coverage (%)", "Raw size", "Unique-text size"],
        [100, 1, 1],
    ):
        for v, name, color in zip(
            variants, ["Demo", "STS full", "Strict full"], colors
        ):
            rr = sorted(
                [
                    r
                    for r in cal
                    if r["variant"] == v
                    and r["population"] == "eligible"
                    and float(r["alpha"]) == 0.1
                ],
                key=lambda r: int(r["n_calibration"]),
            )
            ax.errorbar(
                [int(r["n_calibration"]) for r in rr],
                [scale * float(r[field + "_mean"]) for r in rr],
                yerr=[scale * float(r[field + "_sd"]) for r in rr],
                color=color,
                label=name,
                marker="o",
                capsize=2,
                markersize=3,
            )
        ax.set(xlabel="Calibration prompts", ylabel=label, xticks=[25, 50, 100, 243])
        ax.grid(alpha=0.15)
    axes[0].legend(fontsize=7)
    for ext in ["pdf", "png"]:
        fig.savefig(figures / f"calibration_size.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(10.1, 2.8), layout="constrained")
    for ax, field, label, scale in zip(
        axes,
        ["retained_Y_per_answer", "empty_rate", "nonempty_all_correct_joint"],
        ["Y / prompt", "Empty (%)", "Nonempty acceptable (%)"],
        [1, 100, 100],
    ):
        for (method, name), color in zip(NAMES.items(), colors):
            rr = sorted(
                [r for r in combo if r["method"] == method],
                key=lambda r: float(r["target"]),
            )
            ax.plot(
                [80, 90],
                [scale * float(r[field + "_mean"]) for r in rr],
                "-o",
                color=color,
                label=name,
            )
        ax.set(xlabel="Target (%)", ylabel=label, xticks=[80, 90])
        ax.grid(alpha=0.15)
    axes[0].legend(fontsize=7)
    for ext in ["pdf", "png"]:
        fig.savefig(
            figures / f"combination_utility.{ext}", dpi=200, bbox_inches="tight"
        )
    plt.close(fig)
    text = [
        "# Recomputed paper results",
        "",
        "All numbers below come from this run. SD describes repeated-partition variability.",
        "",
    ]
    for name in [
        "conu_main",
        "cf_calibration",
        "conu_calibration",
        "combination_main",
        "combination_ablations",
    ]:
        rows = csv_read(output / (name + ".csv"))
        text += ["## " + name, ""]
        fields = [
            k
            for k in rows[0]
            if k
            in [
                "variant",
                "method",
                "alpha",
                "target",
                "population",
                "n_calibration",
                "coverage",
                "raw_apss",
                "unique_text_apss",
                "all_correct_rate_mean",
                "retention_micro_mean",
                "empty_rate_mean",
                "retained_Y_per_answer_mean",
            ]
        ]
        text += [
            "| " + " | ".join(fields) + " |",
            "| " + " | ".join(["---"] * len(fields)) + " |",
        ]
        for row in rows:
            values = []
            for k in fields:
                try:
                    values.append(f"{float(row[k]):.6f}")
                except ValueError:
                    values.append(row[k])
            text.append("| " + " | ".join(values) + " |")
        text.append("")
    (output / "TABLES.md").write_text("\n".join(text) + "\n")
