"""
Generate comparison plots for the alternative-methods baseline analysis.

This script reads the saved results for the comparison-to-alternative-methods
run and creates the two summary figures used for that analysis:

* second_omic_prediction.png: cross-omic performance summary for each model.
* phenotype_prediction.png: phenotype prediction summary for each model and omic.

These plots are used for the comparison to alternative methods and are
relevant to Supplementary Figure 11.

Usage:
    python generate_l_and_f_summary_plots.py

Outputs:
    - Summary plots saved in results/<run_identifier>/summary_<omic1>_<omic2>_<phenotype_col>/

Parameters:
    - omic1, omic2, phenotype_col, run_identifier: Set in the script or modify as needed

Notes:
    - The script expects model results to be present in results/<run_identifier>/<model>_<omic1>_<omic2>_<phenotype_col>/final.csv
    - It aggregates the comparison models d, y, x, pd, pdp, l, and mofa
"""

import os

from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from statannotations.Annotator import Annotator
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import matplotlib.patches as mpatches
import numpy as np
import re

# Set these parameters as needed to be similar to the training script
OMIC1 = "microbiome"
OMIC2 = "metabolome"
PHENOTYPE_COL = "disease_progression"
RUN_IDENTIFIER = "example"  # Identifier for the run, can be used to save results in a specific folder
LOCAL_PATH = "."


def second_omic_prediction(df, out_dir):
    """
    Generate a boxplot showing the number of well-predicted second omic features for each model.
    Each point represents a hyperparameter configuration; lines connect identical configurations across models.
    Output: second_omic_prediction.png
    Interpretation: Models with more well-predicted features are more effective at cross-omic prediction.
    """

    os.makedirs(out_dir, exist_ok=True)

    # --------------------------------------------------------
    # Prepare data
    # --------------------------------------------------------

    df = df.copy()

    # Remove MOFA
    df = df[df["model"] != "mofa"].copy()

    # Plot rep 0 for your models, but keep all LOCATE/l rows
    df = df[(df["rep"] == 0) | (df["model"] == "l")].copy()

    # Handle single-network and double-network cases together
    df["LR_new"] = df["LR"].combine_first(df["LR1"])

    # --------------------------------------------------------
    # Aggregate duplicates
    # --------------------------------------------------------

    agg_df = (
        df.groupby(
            ["LR_new", "latent_layer_size_1", "model", "N"],
            as_index=False,
            dropna=False
        )
        .agg(
            mean_value=("significant_correlations2", "mean"),
            std_value=("significant_correlations2", "std")
        )
    )

    # --------------------------------------------------------
    # Rename models
    # --------------------------------------------------------

    model_map = {
        "d": "D",
        "y": "Y",
        "x": "X",
        "pd": "Pd",
        "pdp": "Pdp",
        "l" : "LOCATE"
    }

    df["model"] = df["model"].replace(model_map)
    agg_df["model"] = agg_df["model"].replace(model_map)

    # --------------------------------------------------------
    # X-axis order with separation before l
    # --------------------------------------------------------

    main_models = ["D", "Y", "X", "Pd", "Pdp"]

    present_models = set(df["model"].unique())

    x_order = [m for m in main_models if m in present_models]

    if "LOCATE" in present_models:
        if len(x_order) > 0:
            x_order.append("__gap1__")
        x_order.append("LOCATE")

    tick_labels = ["" if str(x).startswith("__gap") else x for x in x_order]

    # Add dummy row for the gap so seaborn keeps the empty category
    gap_rows = []

    if "__gap1__" in x_order:
        gap_rows.append({
            "model": "__gap1__",
            "significant_correlations2": np.nan,
            "rep": np.nan,
            "LR": np.nan,
            "LR1": np.nan,
            "LR_new": np.nan,
            "latent_layer_size_1": np.nan,
            "N": np.nan,
        })

    if len(gap_rows) > 0:
        df_plot = pd.concat([df, pd.DataFrame(gap_rows)], axis=0, ignore_index=True)
    else:
        df_plot = df.copy()

    x_positions = {model: i for i, model in enumerate(x_order)}

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(6.8, 5.0))

    sns.boxplot(
        data=df_plot,
        x="model",
        y="significant_correlations2",
        order=x_order,
        dodge=True,
        palette=["#D89F9C"] * len(x_order),
        ax=ax
    )

    # --------------------------------------------------------
    # Add mean points with error bars
    # --------------------------------------------------------

    for _, row in agg_df.iterrows():
        model = row["model"]

        if model not in x_positions:
            continue

        x_pos = x_positions[model]

        ax.errorbar(
            x=x_pos,
            y=row["mean_value"],
            fmt="o",
            color="black",
            alpha=0.2,
            capsize=3
        )

    # --------------------------------------------------------
    # Connect related hyperparameter settings across models
    # --------------------------------------------------------

    scatter_points = {}

    for _, row in agg_df.iterrows():
        model = row["model"]

        if model not in x_positions:
            continue

        row_key = (
            row["LR_new"],
            row["latent_layer_size_1"],
            row["model"],
            row["N"],
        )

        scatter_points[row_key] = (
            x_positions[model],
            row["mean_value"]
        )

    grouped = agg_df.groupby(
        ["LR_new", "latent_layer_size_1", "N"],
        dropna=False
    )

    for _, group in grouped:
        if len(group) <= 1:
            continue

        points = []

        for _, row in group.iterrows():
            row_key = (
                row["LR_new"],
                row["latent_layer_size_1"],
                row["model"],
                row["N"],
            )

            if row_key in scatter_points:
                points.append(scatter_points[row_key])

        points = sorted(points, key=lambda x: x[0])

        for i in range(len(points) - 1):
            ax.plot(
                [points[i][0], points[i + 1][0]],
                [points[i][1], points[i + 1][1]],
                color="gray",
                linestyle="-",
                linewidth=0.5,
                alpha=0.6
            )

    # --------------------------------------------------------
    # Separator line before l
    # --------------------------------------------------------

    if "__gap1__" in x_order:
        ax.axvline(
            x=x_order.index("__gap1__"),
            color="lightgray",
            linestyle="--",
            linewidth=0.8,
            zorder=0
        )

    # --------------------------------------------------------
    # Labels and legend
    # --------------------------------------------------------

    ax.set_ylabel("Well-predicted 2nd omic features (n)")

    custom_handle_test = mpatches.Patch(
        facecolor="#D89F9C",
        label="Second omic",
        edgecolor="black",
        linewidth=0.5
    )

    ax.legend(
        handles=[custom_handle_test],
        title="Predicted omic",
        loc="upper left",
        frameon=True
    )

    ax.set_xticks(range(len(x_order)))
    ax.set_xticklabels(tick_labels)

    # Add a little right-side space after l
    ax.set_xlim(ax.get_xlim()[0], ax.get_xlim()[1] + 0.25)

    plt.tight_layout()
    plt.savefig(f"{out_dir}/second_omic_prediction.png", dpi=300)
    plt.close()


def phenotype_prediction(df, out_dir):
    """
    Generate a boxplot of phenotype prediction performance (correlation between true phenotype and predicted phenotype from latent space) for each model and omic.
    Includes statistical significance stars for pairwise model comparisons.
    Output: phenotype_prediction.png
    Interpretation: Higher correlations indicate better phenotype prediction; significance stars show statistically significant differences between models.
    """
    os.makedirs(out_dir, exist_ok=True)

    df = df[(df["rep"] == 0) | (df["model"].isin(["l", "mofa"]))].copy()

    first_df = df[["model", "rf_latent_cor1"]].rename(columns={"rf_latent_cor1": "rf_latent_cor"})
    first_df["omic"] = "first"
    second_df = df[["model", "rf_latent_cor2"]].rename(columns={"rf_latent_cor2": "rf_latent_cor"})
    second_df["omic"] = "second"

    df = pd.concat([first_df, second_df], axis=0, ignore_index=True)
    df["model"] = df["model"].replace({
        "d": "D",
        "y": "Y",
        "x": "X",
        "pd": "Pd",
        "pdp": "Pdp",
        "l": "LOCATE",
        "mofa": "MOFA"
    })
    df = df.dropna(subset=["rf_latent_cor"])  # avoid NaNs reaching the plotter

    order = ["D", "Y", "X", "Pd", "Pdp", "__gap_locate__", "LOCATE", "__gap_mofa__", "MOFA"]
    tick_labels = ["" if str(x).startswith("__gap") else x for x in order]

    hue_order = ["first", "second"]
    custom_palette = {
        "first": "#4E6C97",   # Microbiome
        "second": "#8D4A55",  # Metabolome
    }
    special_palette = {
        "LOCATE": "#4E6C97",  # Microbiome input
        "MOFA": "#6E5A8A",    # Both omics
    }

    main_df = df[~df["model"].isin(["LOCATE", "MOFA"])].copy()
    special_df = df[df["model"].isin(["LOCATE", "MOFA"])].copy()

    # Add dummy gap rows so statannotations accepts the full x-axis order
    gap_rows = []
    for gap_model in ["__gap_locate__", "__gap_mofa__"]:
        for omic in hue_order:
            gap_rows.append({
                "model": gap_model,
                "omic": omic,
                "rf_latent_cor": np.nan,
            })

    df_for_annotator = pd.concat([df, pd.DataFrame(gap_rows)], axis=0, ignore_index=True)

    plt.figure(figsize=(7.4, 5))
    ax = sns.boxplot(
        data=main_df, x="model", y="rf_latent_cor", hue="omic",
        order=order, hue_order=hue_order, dodge=True, palette=custom_palette
    )

    # jittered points (single color; avoid hue palette length mismatch)
    sns.stripplot(
        data=main_df, x="model", y="rf_latent_cor",
        order=order, hue="omic", hue_order=hue_order,
        dodge=True, alpha=0.25, color="black", linewidth=0.2, jitter=0.2
    )

    # Center LOCATE and MOFA manually as single boxes
    rng = np.random.default_rng(27)

    for special_model in ["LOCATE", "MOFA"]:
        vals = special_df[special_df["model"] == special_model]["rf_latent_cor"].dropna().values

        if len(vals) == 0:
            continue

        x_pos = order.index(special_model)

        ax.boxplot(
            vals,
            positions=[x_pos],
            widths=0.45,
            patch_artist=True,
            showfliers=False,
            manage_ticks=False,
            boxprops={
                "facecolor": special_palette[special_model],
                "edgecolor": "black",
                "linewidth": 1,
            },
            medianprops={
                "color": "black",
                "linewidth": 1,
            },
            whiskerprops={
                "color": "black",
                "linewidth": 1,
            },
            capprops={
                "color": "black",
                "linewidth": 1,
            },
        )

        x_jitter = x_pos + rng.uniform(-0.08, 0.08, size=len(vals))

        ax.scatter(
            x_jitter,
            vals,
            color="black",
            alpha=0.25,
            linewidths=0.2,
            s=18,
            zorder=3,
        )

    # Vertical separator lines
    ax.axvline(
        x=order.index("__gap_locate__"),
        color="lightgray",
        linestyle="--",
        linewidth=0.8,
        zorder=0,
    )

    ax.axvline(
        x=order.index("__gap_mofa__"),
        color="lightgray",
        linestyle="--",
        linewidth=0.8,
        zorder=0,
    )

    legend_handles = [
        mpatches.Patch(facecolor="#4E6C97", edgecolor="black", linewidth=0.5, label="Microbiome"),
        mpatches.Patch(facecolor="#8D4A55", edgecolor="black", linewidth=0.5, label="Metabolome"),
        mpatches.Patch(facecolor="#6E5A8A", edgecolor="black", linewidth=0.5, label="Both omics"),
    ]

    ax.legend(
        handles=legend_handles,
        title="Input omic",
        loc="upper left",
        frameon=True
    )

    # define pairs and keep only those with data on both sides
    all_pairs = [
        (("D", "first"), ("Y", "first")),
        (("D", "first"), ("X", "first")),
        (("D", "first"), ("Pd", "first")),
        (("D", "first"), ("Pdp", "first")),
        (("Y", "first"), ("X", "first")),
        (("Y", "first"), ("Pd", "first")),
        (("Y", "first"), ("Pdp", "first")),
        (("X", "first"), ("Pd", "first")),
        (("X", "first"), ("Pdp", "first")),
        (("Pd", "first"), ("Pdp", "first")),
        (("X", "second"), ("Pd", "second")),
        (("X", "second"), ("Pdp", "second")),
        (("Pd", "second"), ("Pdp", "second")),
    ]

    def _group_vals(m, o):
        return df[(df["model"] == m) & (df["omic"] == o)]["rf_latent_cor"].values

    pairs = [p for p in all_pairs if len(_group_vals(*p[0])) and len(_group_vals(*p[1]))]

    # compute MWU p-values then FDR-BH
    if len(pairs) > 0:
        p_vals = []
        for (g1, g2) in pairs:
            v1 = _group_vals(*g1)
            v2 = _group_vals(*g2)
            stat, p = mannwhitneyu(v1, v2, alternative="two-sided")
            p_vals.append(p)

        _, p_vals_fdr, _, _ = multipletests(p_vals, method="fdr_bh")

        # annotate: force using the boxplot geometry to avoid PathCollection issues
        annotator = Annotator(
            ax, pairs, data=df_for_annotator, x="model", y="rf_latent_cor", hue="omic",
            order=order, hue_order=hue_order, plot='boxplot'
        )
        annotator.configure(test=None, text_format="star", loc="inside",
                            verbose=0, hide_non_significant=True)
        annotator.set_pvalues(p_vals_fdr)
        annotator.annotate()

    # finish
    ax.set_ylabel("Phenotype correlation")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(tick_labels)

    # ax.set_ylim(0.1, 0.75)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/phenotype_prediction.png", dpi=300)
    plt.close()



def merge_csv_files(directory, model, cross_omic_parallel_models=False):
    # Get all CSV files in the directory
    csv_files = [file for file in os.listdir(directory) if file.endswith('.csv')]

    # Initialize an empty DataFrame to store merged data
    merged_df = pd.DataFrame()

    # Iterate over each CSV file and merge into the DataFrame
    for file in csv_files:
        # For the parallel models, ignore the first omic prediction files when merging the cross omic prediction results
        if cross_omic_parallel_models and "first_omic_prediction" in file:
            continue
        file_path = os.path.join(directory, file)
        file_name = file_path.split('/')[-1]
        match = re.search(r"f-(\d+)_", file_name)
        fold = int(match.group(1))
        match = re.search(r"f-\d+_(.*)\.csv", file_name)
        hyper = match.group(1)[:-4]
        if model in ["pd", "pdp"]:
            hyper = re.sub(r"_(LR2|hiddenlayers2|latentlayersize2)-[^_]+", "", hyper)
            hyper = hyper.replace("LR1", "LR")
            hyper = hyper.replace("hiddenlayers1", "hiddenlayers")
            hyper = hyper.replace("latentlayersize1", "latentlayersize")

        df = pd.read_csv(file_path)
        df["fold"] = fold
        df["hyper"] = hyper
        merged_df = pd.concat([merged_df, df], ignore_index=True)
    return merged_df





def main():

    # Read all models outputs
    df_dict = {}
    for model in ["d", "y", "x", "pd", "pdp", "l", "mofa"]:
        model_output_path = f"{LOCAL_PATH}/results/{RUN_IDENTIFIER}/{model}_{OMIC1}_{OMIC2}_{PHENOTYPE_COL}/final.csv"
        model_df = pd.read_csv(model_output_path)
        model_df["model"] = model
        if model in ["d", "y", "x", "l", "mofa"]:
            model_df = model_df.rename(columns={"latent_layer_size": "latent_layer_size_1"})
        if model in ["d", "y", "l", "mofa"]:
            model_df = model_df.rename(columns={"significant_correlations": "significant_correlations2"})
            model_df = model_df.rename(columns={"rf_latent_cor": "rf_latent_cor1"})
        df_dict[model] = model_df

    df = pd.concat(df_dict)

    out_dir = f"{LOCAL_PATH}/results/{RUN_IDENTIFIER}/summary_{OMIC1}_{OMIC2}_{PHENOTYPE_COL}"
    if not os.path.exists(f"{out_dir}/"):
        os.makedirs(f"{out_dir}")


    second_omic_prediction(df.copy(), out_dir)
    phenotype_prediction(df.copy(), out_dir)


if __name__ == "__main__":
    main()

