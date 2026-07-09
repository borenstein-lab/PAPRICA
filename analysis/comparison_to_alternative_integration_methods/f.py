#######################################################################
#                            MOFA Model                               #
#######################################################################

# This file is part of the MOFA+ baseline for cross-omic integration.
#
# MOFA is trained only on the training samples in each CV fold. Because the
# mofapy2 wrapper does not expose a simple sklearn-style transform method for
# held-out samples, a RidgeCV projection is fit on the training samples:
#
#     train omics -> native train MOFA factors
#
# The same RidgeCV projection is then applied to both train and held-out test
# samples. This avoids training the phenotype model on native train factors and
# testing it on ridge-projected test factors.
#
# The external grid for this model should contain only:
#   - n_folds
#   - latent_layer_size
#
# LR and neural-network parameters are intentionally not part of the MOFA grid.
# MOFA-specific options such as max_iter and scale_views are kept as internal
# defaults.

#######################################################################
#                              Imports                                #
#######################################################################

import os
import random
import warnings
from functools import partial
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Local utilities
import src.models_utils as models_utils

warnings.filterwarnings("ignore")


#######################################################################
#                              DEFAULTS                               #
#######################################################################


DEFAULT_MAX_ITER = 1000
DEFAULT_SCALE_VIEWS = True
DEFAULT_RIDGE_ALPHAS = np.logspace(-4, 4, 25)


#######################################################################
#                            MOFA Helpers                             #
#######################################################################


def _check_mofapy2():
    """
    Import mofapy2 only when the model is actually trained.
    :return: mofapy2 entry_point class.
    """
    try:
        from mofapy2.run.entry_point import entry_point
        return entry_point
    except ImportError as exc:
        raise ImportError(
            "mofapy2 is not installed in this Python environment.\n"
            "Install it with:\n\n"
            "    pip install mofapy2\n"
        ) from exc


def _safe_numeric_df(df):
    """
    Convert a dataframe to numeric values and replace infinite values with NaN.
    """
    numeric_df = df.copy()
    numeric_df = numeric_df.apply(pd.to_numeric, errors="coerce")
    numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan)
    return numeric_df


def _make_feature_names(df, prefix):
    """
    Create unique feature names for a MOFA view.
    """
    return [f"{prefix}_{str(col)}" for col in df.columns]


def _safe_spearman(a, b):
    """
    Spearman correlation that returns NaN instead of raising on constant inputs.
    """
    r = spearmanr(a, b)[0]
    return np.nan if np.isnan(r) else r


def _assert_no_duplicate_samples(df, sample_col, name):
    """
    Raise a clear error if a fold contains duplicate sample IDs.
    """
    if df[sample_col].duplicated().any():
        duplicates = df.loc[df[sample_col].duplicated(), sample_col].head(5).tolist()
        raise ValueError(
            f"{name} has duplicated sample IDs. Example duplicates: {duplicates}"
        )


def align_fold_data(df1, df2, metadata, sample_col="sample"):
    """
    Align df1, df2, and metadata to the same samples and row order.
    """
    df1 = df1.copy()
    df2 = df2.copy()
    metadata = metadata.copy()

    _assert_no_duplicate_samples(df1, sample_col, "df1")
    _assert_no_duplicate_samples(df2, sample_col, "df2")
    _assert_no_duplicate_samples(metadata, sample_col, "metadata")

    samples1 = list(df1[sample_col].values)
    set1 = set(samples1)
    set2 = set(df2[sample_col].values)
    set_metadata = set(metadata[sample_col].values)

    if set1 != set2:
        only1 = sorted(list(set1 - set2))[:5]
        only2 = sorted(list(set2 - set1))[:5]
        raise ValueError(
            "df1 and df2 do not contain the same samples.\n"
            f"Examples only in df1: {only1}\n"
            f"Examples only in df2: {only2}"
        )

    if not set1.issubset(set_metadata):
        missing = sorted(list(set1 - set_metadata))[:5]
        raise ValueError(
            "Some omic samples are missing from metadata.\n"
            f"Examples: {missing}"
        )

    df2 = df2.set_index(sample_col).loc[samples1].reset_index()
    metadata = metadata.set_index(sample_col).loc[samples1].reset_index()

    return df1, df2, metadata


def run_mofa_train(train_df1, train_df2, omic1, omic2, n_factors,
                   max_iter=DEFAULT_MAX_ITER, seed=42,
                   scale_views=DEFAULT_SCALE_VIEWS, outfile=None,
                   save_data=False):
    """
    Train MOFA on paired training samples from two omics.

    :param train_df1: Training dataframe for omic1, indexed by sample.
    :param train_df2: Training dataframe for omic2, indexed by sample.
    :param omic1: Name of the first omic view.
    :param omic2: Name of the second omic view.
    :param n_factors: Number of MOFA factors.
    :param max_iter: Maximum MOFA training iterations.
    :param seed: Random seed for MOFA.
    :param scale_views: Whether MOFA should scale views internally.
    :param outfile: Optional HDF5 path for the trained MOFA model.
    :param save_data: Whether to save data inside the MOFA HDF5 file.
    :return: Native train MOFA factors and the trained entry point object.
    """
    entry_point = _check_mofapy2()

    train_df1 = _safe_numeric_df(train_df1)
    train_df2 = _safe_numeric_df(train_df2)

    if not train_df1.index.equals(train_df2.index):
        raise ValueError(
            "train_df1 and train_df2 must have the same sample order/index."
        )

    ent = entry_point()
    ent.set_data_options(scale_views=scale_views, scale_groups=False)

    views_names = [omic1, omic2]
    groups_names = ["group_0"]
    samples_names = [list(map(str, train_df1.index))]
    features_names = [
        _make_feature_names(train_df1, omic1),
        _make_feature_names(train_df2, omic2),
    ]
    data = [
        [train_df1.values.astype(float)],
        [train_df2.values.astype(float)],
    ]

    ent.set_data_matrix(
        data,
        views_names=views_names,
        groups_names=groups_names,
        samples_names=samples_names,
        features_names=features_names,
    )
    ent.set_model_options(
        factors=int(n_factors),
        spikeslab_weights=True,
        ard_weights=True,
    )
    ent.set_train_options(
        iter=int(max_iter),
        convergence_mode="fast",
        dropR2=None,
        gpu_mode=False,
        seed=int(seed),
        verbose=False,
    )

    ent.build()
    ent.run()

    if outfile is not None:
        ent.save(outfile, save_data=save_data)

    factors = ent.model.nodes["Z"].getExpectation()
    z = factors[0] if isinstance(factors, list) else factors
    z = np.asarray(z)

    if z.shape[0] == int(n_factors) and z.shape[1] == train_df1.shape[0]:
        z = z.T

    train_factors_df = pd.DataFrame(
        z,
        index=train_df1.index,
        columns=[f"Factor{i + 1}" for i in range(z.shape[1])]
    )

    return train_factors_df, ent


def project_train_and_test_to_mofa_space(train_concat, test_concat,
                                         train_factors,
                                         alphas=DEFAULT_RIDGE_ALPHAS):
    """
    Fit a RidgeCV encoder from training omics to native MOFA factors and apply
    it to train and test samples.
    """
    train_concat = _safe_numeric_df(train_concat)
    test_concat = _safe_numeric_df(test_concat)

    if train_concat.isna().any().any() or test_concat.isna().any().any():
        raise ValueError(
            "MOFA+ projection received NaN values. MOFA can handle "
            "missing values, but RidgeCV cannot. Handle missing values within "
            "the training fold before projection."
        )

    model = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=alphas)
    )
    model.fit(train_concat, train_factors.values)

    train_projected_df = pd.DataFrame(
        model.predict(train_concat),
        index=train_concat.index,
        columns=train_factors.columns
    )
    test_projected_df = pd.DataFrame(
        model.predict(test_concat),
        index=test_concat.index,
        columns=train_factors.columns
    )

    projection_r = [
        _safe_spearman(train_factors[col].values, train_projected_df[col].values)
        for col in train_factors.columns
    ]

    ridge_step = model.named_steps["ridgecv"]
    projection_info = {
        "ridge_alpha": ridge_step.alpha_,
        "projection_train_factor_spearman": projection_r,
        "projection_train_mean_spearman": np.nanmean(projection_r),
        "projection_train_min_spearman": np.nanmin(projection_r),
    }

    return train_projected_df, test_projected_df, projection_info


#######################################################################
#                             TRAINING                                #
#######################################################################


def grid_search(param_grid, get_data_func, omic1, omic2, phenotype_col,
                output_path=".", run_identifier="", num_processes=8,
                quiet_mode=True, skip_plots=True):
    """
    Perform a grid search for the MOFA+ model.

    :param param_grid: Hyperparameter grid. Only n_folds and latent_layer_size
    are used; old LR/neural-network parameters are ignored.
    :param get_data_func: Function that returns ([omic1_df, omic2_df], metadata).
    :param omic1: The first omic type.
    :param omic2: The second omic type.
    :param phenotype_col: Metadata column used for phenotype prediction.
    :param output_path: Base path where results will be saved.
    :param run_identifier: Identifier appended to the results path.
    :param num_processes: Number of parallel jobs.
    :param quiet_mode: If True, suppresses progress messages.
    :param skip_plots: Kept for API compatibility. Plots are not generated here.
    :return: None. A final CSV is saved under the model output directory.
    """
    model_output_path = (
        f"{output_path}/results/{run_identifier}/mofa_{omic1}_{omic2}_{phenotype_col}"
    )

    if not quiet_mode:
        print("Running MOFA+ model...")
        print(f"The results will be saved to: {model_output_path}")

    _create_output_dirs(model_output_path)

    param_combinations = _build_param_combinations(param_grid)
    random.shuffle(param_combinations)

    omics_df, metadata = get_data_func(omic1, omic2, phenotype_col)

    partial_func = partial(train_predict_cv_parallel,
                           omic1=omic1,
                           omic2=omic2,
                           omics_df=omics_df,
                           metadata=metadata,
                           phenotype_col=phenotype_col,
                           output_path=model_output_path,
                           quiet_mode=quiet_mode,
                           skip_plots=skip_plots)

    results = Parallel(n_jobs=num_processes)(
        delayed(partial_func)(params) for params in param_combinations
    )

    hyper_df = pd.DataFrame(results)
    hyper_df.to_csv(f"{model_output_path}/final.csv", index=False)

    if not quiet_mode:
        print("Grid search completed. Results saved to "
              f"{model_output_path}/final.csv")


def train_predict_cv_parallel(params, omic1, omic2, omics_df, metadata,
                              phenotype_col, output_path, quiet_mode,
                              skip_plots=True):
    """
    Train and evaluate MOFA+ for one hyperparameter combination.
    """
    param_index, grid_params = params
    n_folds = int(grid_params["n_folds"])
    latent_layer_size = int(grid_params["latent_layer_size"])

    df1 = omics_df[0]
    df2 = omics_df[1]

    n_input_features1 = df1.shape[1] - 1
    n_input_features2 = df2.shape[1] - 1
    subject_df = metadata.groupby("subject", as_index=False)[phenotype_col].mean()

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    kf_split = kf.split(range(subject_df.shape[0]))

    rf_original = []
    rf_latent = []
    rf_decoded = []
    significant_correlations_arr = []
    ridge_alpha_arr = []
    projection_mean_arr = []
    projection_min_arr = []

    for fold, (train_index, test_index) in enumerate(kf_split):
        if not quiet_mode:
            print(f"Fold {fold + 1}/{n_folds} with parameters: "
                  f"latent_layer_size={latent_layer_size}")

        train_metadata, test_metadata = _split_metadata_by_subject(
            metadata=metadata,
            subject_df=subject_df,
            train_index=train_index,
            test_index=test_index
        )

        train_df1, test_df1 = _split_omic_by_samples(df1, train_metadata, test_metadata)
        train_df2, test_df2 = _split_omic_by_samples(df2, train_metadata, test_metadata)

        train_df1, train_df2, train_metadata = align_fold_data(
            train_df1,
            train_df2,
            train_metadata
        )
        test_df1, test_df2, test_metadata = align_fold_data(
            test_df1,
            test_df2,
            test_metadata
        )

        params_string = (
            f"f-{fold}_latentlayersize-{latent_layer_size}_params-{param_index}"
        )

        data_dict, native_factors_df, projection_info = init_and_project(
            train_df1=train_df1.drop(columns=["sample"]),
            test_df1=test_df1.drop(columns=["sample"]),
            train_df2=train_df2.drop(columns=["sample"]),
            test_df2=test_df2.drop(columns=["sample"]),
            train_samples=train_metadata["sample"].values,
            test_samples=test_metadata["sample"].values,
            omic1=omic1,
            omic2=omic2,
            latent_layer_size=latent_layer_size,
            fold=fold,
            mofa_outfile=(
                f"{output_path}/processed/"
                f"mofa_model_{params_string}.hdf5"
            )
        )

        rf_dict = models_utils.get_rf_prediction(
            data_dict,
            train_metadata,
            test_metadata,
            phenotype_col
        )

        _save_processed_outputs(
            data_dict=data_dict,
            native_factors_df=native_factors_df,
            projection_info=projection_info,
            output_path=output_path,
            params_string=params_string,
            train_metadata=train_metadata,
            test_metadata=test_metadata
        )

        rf_original.append(rf_dict["Original"])
        rf_latent.append(rf_dict["Latent"])
        rf_decoded.append(rf_dict.get("Decoded", np.nan))
        significant_correlations_arr.append(np.nan)
        ridge_alpha_arr.append(projection_info["ridge_alpha"])
        projection_mean_arr.append(projection_info["projection_train_mean_spearman"])
        projection_min_arr.append(projection_info["projection_train_min_spearman"])

    return {
        "method": "MOFA+",
        "n_folds": n_folds,
        "latent_layer_size": latent_layer_size,
        "mofa_max_iter": DEFAULT_MAX_ITER,
        "rf_orig_cor": np.nanmean(rf_original),
        "rf_latent_cor": np.nanmean(rf_latent),
        "rf_decoded_cor": np.nanmean(rf_decoded),
        "significant_correlations": np.nanmean(significant_correlations_arr),
        "number_of_features1": n_input_features1,
        "number_of_features2": n_input_features2,
        "mofa_ridge_alpha_mean": np.nanmean(ridge_alpha_arr),
        "mofa_projection_train_mean_spearman": np.nanmean(projection_mean_arr),
        "mofa_projection_train_min_spearman": np.nanmean(projection_min_arr),
    }


def init_and_project(train_df1, test_df1, train_df2, test_df2, train_samples,
                     test_samples, omic1, omic2, latent_layer_size, fold,
                     mofa_outfile=None):
    """
    Train MOFA on train samples and project train/test samples into MOFA space.
    """
    train_df1 = _with_sample_index(train_df1, train_samples)
    test_df1 = _with_sample_index(test_df1, test_samples)
    train_df2 = _with_sample_index(train_df2, train_samples)
    test_df2 = _with_sample_index(test_df2, test_samples)

    seed = 42 + int(fold)
    native_factors_df, _ = run_mofa_train(
        train_df1=train_df1,
        train_df2=train_df2,
        omic1=omic1,
        omic2=omic2,
        n_factors=latent_layer_size,
        max_iter=DEFAULT_MAX_ITER,
        seed=seed,
        scale_views=DEFAULT_SCALE_VIEWS,
        outfile=mofa_outfile,
        save_data=False
    )

    train_concat = pd.concat(
        [train_df1.add_prefix(f"{omic1}_"), train_df2.add_prefix(f"{omic2}_")],
        axis=1
    )
    test_concat = pd.concat(
        [test_df1.add_prefix(f"{omic1}_"), test_df2.add_prefix(f"{omic2}_")],
        axis=1
    )

    train_latent_df, test_latent_df, projection_info = (
        project_train_and_test_to_mofa_space(
            train_concat=train_concat,
            test_concat=test_concat,
            train_factors=native_factors_df
        )
    )

    data_dict = {
        "Original": {
            "train_df": train_df1.reset_index(drop=True),
            "test_df": test_df1.reset_index(drop=True),
        },
        "Latent": {
            "train_df": train_latent_df.reset_index(drop=True),
            "test_df": test_latent_df.reset_index(drop=True),
        },
        "Decoded": {
            "train_df": train_latent_df.reset_index(drop=True),
            "test_df": test_latent_df.reset_index(drop=True),
        },
    }

    return data_dict, native_factors_df, projection_info


#######################################################################
#                           HELPER FUNCTIONS                          #
#######################################################################


def _create_output_dirs(output_path):
    """
    Create the output folders used by the MOFA+ model.
    """
    os.makedirs(output_path, exist_ok=True)
    os.makedirs(f"{output_path}/processed", exist_ok=True)
    os.makedirs(f"{output_path}/hyper/tmp", exist_ok=True)


def _build_param_combinations(param_grid):
    """
    Build MOFA combinations from only n_folds and latent_layer_size.
    """
    n_folds_values = _get_grid_values(param_grid, ["n_folds"])
    latent_values = _get_grid_values(
        param_grid,
        ["latent_layer_size", "latent_layer_size_1", "n_factors"]
    )

    combinations = []
    for index, (n_folds, latent_layer_size) in enumerate(
        product(n_folds_values, latent_values)
    ):
        combinations.append((
            index,
            {
                "n_folds": n_folds,
                "latent_layer_size": latent_layer_size,
            }
        ))

    return combinations


def _get_grid_values(param_grid, possible_names):
    """
    Retrieve a grid value list by any accepted parameter name.
    """
    for name in possible_names:
        if name in param_grid:
            values = param_grid[name]
            if isinstance(values, (list, tuple, np.ndarray, pd.Series)):
                return list(values)
            return [values]

    expected = " or ".join(possible_names)
    raise KeyError(
        f"Missing required MOFA grid parameter: {expected}. "
        "The MOFA grid should include n_folds and latent_layer_size."
    )


def _split_metadata_by_subject(metadata, subject_df, train_index, test_index):
    """
    Split metadata by subject-level CV indices.
    """
    subject_df = subject_df.copy()
    subject_df["tmp_index"] = range(len(subject_df))

    train_subjects = subject_df.loc[
        subject_df["tmp_index"].isin(train_index),
        "subject"
    ].values
    test_subjects = subject_df.loc[
        subject_df["tmp_index"].isin(test_index),
        "subject"
    ].values

    train_metadata = metadata[metadata["subject"].isin(train_subjects)].copy()
    test_metadata = metadata[metadata["subject"].isin(test_subjects)].copy()

    return train_metadata, test_metadata


def _split_omic_by_samples(df, train_metadata, test_metadata):
    """
    Split an omic dataframe according to train and test metadata samples.
    """
    train_samples = train_metadata["sample"].values
    test_samples = test_metadata["sample"].values

    train_df = df[df["sample"].isin(train_samples)].copy()
    test_df = df[df["sample"].isin(test_samples)].copy()

    return train_df, test_df


def _with_sample_index(df, samples):
    """
    Attach sample IDs as the dataframe index expected by MOFA.
    """
    indexed_df = df.copy()
    indexed_df.index = samples
    return indexed_df


def _save_processed_outputs(data_dict, native_factors_df, projection_info,
                            output_path, params_string, train_metadata,
                            test_metadata):
    """
    Save processed representations and MOFA+ diagnostics for this fold.
    """
    processed_path = f"{output_path}/processed"

    train_metadata.to_csv(
        f"{processed_path}/train_metadata_{params_string}.csv",
        index=False
    )
    test_metadata.to_csv(
        f"{processed_path}/test_metadata_{params_string}.csv",
        index=False
    )

    native_factors_df.to_csv(
        f"{processed_path}/train_latent_native_mofa_{params_string}.csv"
    )

    for split in ["train", "test"]:
        for space in ["Original", "Latent", "Decoded"]:
            df = data_dict[space][f"{split}_df"]
            filename = f"{split}_{space.lower()}_{params_string}.csv"
            df.to_csv(f"{processed_path}/{filename}")

    projection_df = pd.DataFrame({
        "factor": native_factors_df.columns,
        "projection_train_spearman": (
            projection_info["projection_train_factor_spearman"]
        )
    })
    projection_df.to_csv(
        f"{processed_path}/mofa_ridge_projection_quality_{params_string}.csv",
        index=False
    )


#######################################################################
#                         LEGACY COMPATIBILITY                        #
#######################################################################


def train_plot_cor(fold,
                   omic1,
                   omic2,
                   train_df1,
                   test_df1,
                   train_df2,
                   test_df2,
                   train_metadata,
                   test_metadata,
                   metadata_col=None,
                   latent_layer_size=None,
                   latent_layer_size1=None,
                   output_path=None,
                   param_id=None,
                   skip_plots=True,
                   phenotype_col=None,
                   **kwargs):
    """
    Compatibility wrapper for older scripts that imported train_plot_cor directly.
    """
    metadata_col = metadata_col or phenotype_col
    latent_layer_size = latent_layer_size or latent_layer_size1

    if metadata_col is None:
        raise ValueError("metadata_col or phenotype_col must be provided.")
    if latent_layer_size is None:
        raise ValueError("latent_layer_size or latent_layer_size1 must be provided.")

    params_string = (
        f"f-{fold}_latentlayersize-{latent_layer_size}_legacy"
        if param_id is None
        else f"f-{fold}_latentlayersize-{latent_layer_size}_params-{param_id}"
    )

    if output_path:
        _create_output_dirs(output_path)

    data_dict, native_factors_df, projection_info = init_and_project(
        train_df1=train_df1,
        test_df1=test_df1,
        train_df2=train_df2,
        test_df2=test_df2,
        train_samples=train_metadata["sample"].values,
        test_samples=test_metadata["sample"].values,
        omic1=omic1,
        omic2=omic2,
        latent_layer_size=latent_layer_size,
        fold=fold,
        mofa_outfile=(
            f"{output_path}/processed/mofa_model_{params_string}.hdf5"
            if output_path
            else None
        )
    )

    rf_dict = models_utils.get_rf_prediction(
        data_dict,
        train_metadata,
        test_metadata,
        metadata_col
    )

    var_dict = {
        "orig_train_var": np.mean(data_dict["Original"]["train_df"].var()),
        "decoded_train_var": np.mean(data_dict["Decoded"]["train_df"].var()),
        "orig_test_var": np.mean(data_dict["Original"]["test_df"].var()),
        "decoded_test_var": np.mean(data_dict["Decoded"]["test_df"].var()),
    }
    loss_dict = {
        "final_losses": [np.nan],
        "final_losses_test": [np.nan],
    }
    dpt_dict = {
        "mofa_ridge_alpha": projection_info["ridge_alpha"],
        "mofa_projection_train_mean_spearman": (
            projection_info["projection_train_mean_spearman"]
        ),
        "mofa_projection_train_min_spearman": (
            projection_info["projection_train_min_spearman"]
        ),
        "mofa_projection_train_factor_spearman": (
            projection_info["projection_train_factor_spearman"]
        ),
    }

    if output_path:
        _save_processed_outputs(
            data_dict=data_dict,
            native_factors_df=native_factors_df,
            projection_info=projection_info,
            output_path=output_path,
            params_string=params_string,
            train_metadata=train_metadata,
            test_metadata=test_metadata
        )

    return data_dict, rf_dict, var_dict, loss_dict, dpt_dict, np.nan

