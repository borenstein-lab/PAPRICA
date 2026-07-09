#######################################################################
#                             L Model                                 #
#######################################################################

# This file is part of the L model for cross-omic prediction.
# The L model uses LOCATE to learn an intermediate representation of one omic
# profile and predict a second omic profile from that representation.
#
# This code follows the same public training flow as the D model:
#   1. grid search over selected hyperparameters
#   2. subject-level cross-validation
#   3. cross-omic prediction evaluation
#   4. phenotype prediction from Original, Latent, and Decoded spaces
#
# For LOCATE, the external grid should contain only:
#   - n_folds
#   - LR
#   - latent_layer_size
#
# These are mapped internally to LOCATE as:
#   - LR -> lr_rep
#   - latent_layer_size -> representation_size
#
# All other LOCATE parameters are left at the installed LOCATE defaults.

#######################################################################
#                              Imports                                #
#######################################################################

import inspect
import os
import random
import warnings
from datetime import datetime
from functools import partial
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold, train_test_split

# Local utilities
import src.models_utils as models_utils

warnings.filterwarnings("ignore")


#######################################################################
#                         LOCATE Utilities                            #
#######################################################################


def _check_locate():
    """
    Import LOCATE only when the model is actually trained.
    :return: Imported LOCATE module.
    """
    try:
        import LOCATE
        return LOCATE
    except ImportError as exc:
        raise ImportError(
            "LOCATE-model is not installed in this environment.\n"
            "Install it with:\n\n"
            "    pip install LOCATE-model\n"
        ) from exc


def _disable_lightning_loggers():
    """
    Disable TensorBoard / Lightning logging inside LOCATE.

    Some LOCATE / Lightning combinations crash while logging scalar hyperparameters.
    This patch affects logging only, not training.
    """

    def _no_op_log_metrics(self, metrics, step=None):
        return None

    def _no_op_log_hyperparams(self, params, metrics=None, *args, **kwargs):
        return None

    logger_paths = [
        "pytorch_lightning.loggers",
        "pytorch_lightning.loggers.tensorboard",
        "lightning.pytorch.loggers",
        "lightning.pytorch.loggers.tensorboard",
        "lightning_fabric.loggers.tensorboard",
    ]

    for module_path in logger_paths:
        try:
            module = __import__(module_path, fromlist=["TensorBoardLogger"])
            logger = module.TensorBoardLogger
            logger.log_metrics = _no_op_log_metrics
            logger.log_hyperparams = _no_op_log_hyperparams
        except Exception:
            pass


def _get_locate_training_kwargs(LOCATE, LR, latent_layer_size):
    """
    Build LOCATE keyword arguments according to the installed LOCATE signature.

    Only the two externally tuned LOCATE parameters are passed:
        latent_layer_size -> representation_size
        LR                -> lr_rep
    """
    signature = inspect.signature(LOCATE.LOCATE_training)
    supported_args = set(signature.parameters.keys())

    kwargs = {}
    if "representation_size" in supported_args:
        kwargs["representation_size"] = int(latent_layer_size)
    if "lr_rep" in supported_args:
        kwargs["lr_rep"] = float(LR)

    return kwargs


def _call_locate_training(LOCATE, train_df1, train_df2, val_df1, val_df2,
                          LR, latent_layer_size):
    """
    Train LOCATE while passing only the selected tuned arguments.
    :return: Trained LOCATE model and the kwargs actually passed to LOCATE.
    """
    _disable_lightning_loggers()
    locate_kwargs = _get_locate_training_kwargs(LOCATE, LR, latent_layer_size)

    model = LOCATE.LOCATE_training(
        train_df1,
        train_df2,
        val_df1,
        val_df2,
        **locate_kwargs
    )

    return model, locate_kwargs


#######################################################################
#                             TRAINING                                #
#######################################################################


def grid_search(param_grid, get_data_func, omic1, omic2, phenotype_col,
                output_path=".", run_identifier="", num_processes=8,
                quiet_mode=True, skip_plots=True):
    """
    Perform a grid search for the L model.

    :param param_grid: Hyperparameter grid. The intended external grid contains only
    n_folds, LR, and latent_layer_size. Legacy aliases are accepted but not required.
    :param get_data_func: Function that returns ([omic1_df, omic2_df], metadata).
    Omic dataframes must contain a "sample" column. Metadata must contain "sample",
    "subject", and phenotype_col.
    :param omic1: The input omic type.
    :param omic2: The output omic type.
    :param phenotype_col: Metadata column used for phenotype prediction.
    :param output_path: Base path where results will be saved.
    :param run_identifier: Identifier appended to the results path.
    :param num_processes: Number of parallel jobs.
    :param quiet_mode: If True, suppresses progress messages.
    :param skip_plots: Compatibility flag. LOCATE plots are not generated here.
    :return: None. A final CSV is saved under the model output directory.
    """
    model_output_path = (
        f"{output_path}/results/{run_identifier}/l_{omic1}_{omic2}_{phenotype_col}"
    )

    if not quiet_mode:
        print("Running L model...")
        print(f"The results will be saved to: {model_output_path}")

    _create_output_dirs(model_output_path)

    param_names = list(param_grid.keys())
    param_combinations = list(enumerate(product(*param_grid.values())))
    random.shuffle(param_combinations)

    omics_df, metadata = get_data_func(omic1, omic2, phenotype_col)

    partial_func = partial(train_predict_cv_parallel,
                           param_names=param_names,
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


def train_predict_cv_parallel(params, param_names, omics_df, metadata,
                              phenotype_col, output_path, quiet_mode,
                              skip_plots=True):
    """
    Train and evaluate LOCATE for one hyperparameter combination.

    :param params: Tuple of (parameter index, parameter values).
    :param param_names: Names corresponding to parameter values.
    :param omics_df: List of two omic dataframes.
    :param metadata: Metadata dataframe.
    :param phenotype_col: Phenotype column for downstream RF prediction.
    :param output_path: Path where outputs are saved.
    :param quiet_mode: If True, suppresses progress messages.
    :param skip_plots: Kept for compatibility with earlier L model calls.
    :return: A dictionary with averaged CV results.
    """
    param_index, param_values = params
    grid_params = dict(zip(param_names, param_values))
    n_folds, LR, latent_layer_size = _parse_grid_params(grid_params)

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
    locate_kwargs_used_arr = []

    for fold, (train_index, test_index) in enumerate(kf_split):
        if not quiet_mode:
            print(f"Fold {fold + 1}/{n_folds} with parameters: "
                  f"LR={LR}, latent_layer_size={latent_layer_size}")

        train_metadata, test_metadata = _split_metadata_by_subject(
            metadata=metadata,
            subject_df=subject_df,
            train_index=train_index,
            test_index=test_index
        )

        train_df1, test_df1 = _split_omic_by_samples(df1, train_metadata, test_metadata)
        train_df2, test_df2 = _split_omic_by_samples(df2, train_metadata, test_metadata)

        train_df1, train_df2, train_metadata = _align_by_sample(
            train_df1, train_df2, train_metadata
        )
        test_df1, test_df2, test_metadata = _align_by_sample(
            test_df1, test_df2, test_metadata
        )

        params_string = (
            f"f-{fold}_LR-{LR}_latentlayersize-{latent_layer_size}"
            f"_params-{param_index}"
        )

        data_dict, locate_kwargs_used = init_and_train(
            train_df1=train_df1.drop(columns=["sample"]),
            test_df1=test_df1.drop(columns=["sample"]),
            train_df2=train_df2.drop(columns=["sample"]),
            test_df2=test_df2.drop(columns=["sample"]),
            train_samples=train_metadata["sample"].values,
            test_samples=test_metadata["sample"].values,
            LR=LR,
            latent_layer_size=latent_layer_size,
            fold=fold,
            quiet_mode=quiet_mode,
        )

        pred_output_path = (
            f"{output_path}/cross_omic_predictions/{params_string}.csv"
        )
        n_predicted = models_utils.get_omic_prediction(
            test_df2.drop(columns=["sample"]),
            data_dict["Decoded"]["test_df"],
            pred_output_path
        )

        rf_dict = models_utils.get_rf_prediction(
            data_dict,
            train_metadata,
            test_metadata,
            phenotype_col
        )

        _save_processed_outputs(
            data_dict=data_dict,
            output_path=output_path,
            params_string=params_string,
            locate_kwargs_used=locate_kwargs_used,
            train_metadata=train_metadata,
            test_metadata=test_metadata
        )

        rf_original.append(rf_dict["Original"])
        rf_latent.append(rf_dict["Latent"])
        rf_decoded.append(rf_dict.get("Decoded", np.nan))
        significant_correlations_arr.append(n_predicted)
        locate_kwargs_used_arr.append(locate_kwargs_used)

    return {
        "n_folds": n_folds,
        "LR": LR,
        "latent_layer_size": latent_layer_size,
        "rf_orig_cor": np.mean(rf_original),
        "rf_latent_cor": np.mean(rf_latent),
        "rf_decoded_cor": np.nanmean(rf_decoded),
        "significant_correlations": np.mean(significant_correlations_arr),
        "number_of_features1": n_input_features1,
        "number_of_features2": n_input_features2,
        "locate_kwargs_used": (
            str(locate_kwargs_used_arr[0]) if locate_kwargs_used_arr else "{}"
        ),
    }


def init_and_train(train_df1, test_df1, train_df2, test_df2, train_samples,
                   test_samples, LR, latent_layer_size, fold, quiet_mode):
    """
    Train LOCATE and return Original, Latent, and Decoded representations.

    :param train_df1: Training input omic dataframe without sample column.
    :param test_df1: Test input omic dataframe without sample column.
    :param train_df2: Training output omic dataframe without sample column.
    :param test_df2: Test output omic dataframe without sample column.
    :param train_samples: Ordered train sample IDs.
    :param test_samples: Ordered test sample IDs.
    :param LR: LOCATE representation learning rate.
    :param latent_layer_size: LOCATE representation size.
    :param fold: Current CV fold index.
    :param quiet_mode: If True, suppresses progress messages.
    :return: Data dictionary and LOCATE kwargs used.
    """
    LOCATE = _check_locate()

    train_df1 = _with_sample_index(train_df1, train_samples)
    test_df1 = _with_sample_index(test_df1, test_samples)
    train_df2 = _with_sample_index(train_df2, train_samples)
    test_df2 = _with_sample_index(test_df2, test_samples)

    train_inner_idx, val_inner_idx = train_test_split(
        np.arange(train_df1.shape[0]),
        test_size=0.2,
        random_state=42 + int(fold),
        shuffle=True
    )

    model, locate_kwargs_used = _call_locate_training(
        LOCATE=LOCATE,
        train_df1=train_df1.iloc[train_inner_idx],
        train_df2=train_df2.iloc[train_inner_idx],
        val_df1=train_df1.iloc[val_inner_idx],
        val_df2=train_df2.iloc[val_inner_idx],
        LR=LR,
        latent_layer_size=latent_layer_size
    )

    if not quiet_mode:
        print(f"LOCATE kwargs used: {locate_kwargs_used}")

    train_latent, train_decoded = LOCATE.LOCATE_predict(
        model,
        train_df1,
        train_df2.columns
    )
    test_latent, test_decoded = LOCATE.LOCATE_predict(
        model,
        test_df1,
        train_df2.columns
    )

    data_dict = {
        "Original": {
            "train_df": train_df1.reset_index(drop=True),
            "test_df": test_df1.reset_index(drop=True),
        },
        "Latent": {
            "train_df": _make_latent_df(train_latent),
            "test_df": _make_latent_df(test_latent),
        },
        "Decoded": {
            "train_df": pd.DataFrame(
                _as_2d_array(train_decoded),
                columns=train_df2.columns
            ),
            "test_df": pd.DataFrame(
                _as_2d_array(test_decoded),
                columns=test_df2.columns
            ),
        },
    }

    return data_dict, locate_kwargs_used


#######################################################################
#                           HELPER FUNCTIONS                          #
#######################################################################


def _create_output_dirs(output_path):
    """
    Create the output folders used by the L model.
    """
    os.makedirs(output_path, exist_ok=True)
    os.makedirs(f"{output_path}/cross_omic_predictions", exist_ok=True)
    os.makedirs(f"{output_path}/processed", exist_ok=True)
    os.makedirs(f"{output_path}/hyper/tmp", exist_ok=True)


def _parse_grid_params(grid_params):
    """
    Read the intended L-model grid and accept common legacy aliases.
    """
    n_folds = _get_required_param(grid_params, ["n_folds"])
    LR = _get_required_param(grid_params, ["LR", "lr", "lr1"])
    latent_layer_size = _get_required_param(
        grid_params,
        ["latent_layer_size", "latent_layer_size_1"]
    )

    return int(n_folds), float(LR), int(latent_layer_size)


def _get_required_param(grid_params, possible_names):
    """
    Retrieve a grid parameter by any accepted name.
    """
    for name in possible_names:
        if name in grid_params:
            return grid_params[name]

    expected = " or ".join(possible_names)
    raise KeyError(
        f"Missing required L-model grid parameter: {expected}. "
        "The L grid should include n_folds, LR, and latent_layer_size."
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


def _align_by_sample(df1, df2, metadata):
    """
    Keep only samples shared by both omics and metadata, then align row order.
    """
    common_samples = (
        pd.Index(metadata["sample"])
        .intersection(df1["sample"])
        .intersection(df2["sample"])
    )

    df1 = df1.set_index("sample").loc[common_samples].reset_index()
    df2 = df2.set_index("sample").loc[common_samples].reset_index()
    metadata = metadata.set_index("sample").loc[common_samples].reset_index()

    return df1, df2, metadata


def _with_sample_index(df, samples):
    """
    Attach sample IDs as the dataframe index expected by LOCATE.
    """
    indexed_df = df.copy()
    indexed_df.index = samples
    return indexed_df


def _make_latent_df(latent_array):
    """
    Convert LOCATE latent output to a named dataframe.
    """
    latent_df = pd.DataFrame(_as_2d_array(latent_array))
    latent_df.columns = [f"LOCATE_Z{i + 1}" for i in range(latent_df.shape[1])]
    return latent_df


def _as_2d_array(values):
    """
    Convert LOCATE outputs to a 2D numpy array.
    """
    array = np.asarray(values)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    return array


def _save_processed_outputs(data_dict, output_path, params_string,
                            locate_kwargs_used, train_metadata, test_metadata):
    """
    Save processed representations and LOCATE diagnostics for this fold.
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

    for split in ["train", "test"]:
        for space in ["Original", "Latent", "Decoded"]:
            df = data_dict[space][f"{split}_df"]
            filename = f"{split}_{space.lower()}_{params_string}.csv"
            df.to_csv(f"{processed_path}/{filename}")

    pd.DataFrame([locate_kwargs_used]).to_csv(
        f"{processed_path}/locate_kwargs_used_{params_string}.csv",
        index=False
    )


#######################################################################
#                         LEGACY COMPATIBILITY                        #
#######################################################################


def train_plot_cor(fold,
                   omic1=None,
                   omic2=None,
                   train_df1=None,
                   test_df1=None,
                   train_df2=None,
                   test_df2=None,
                   train_metadata=None,
                   test_metadata=None,
                   metadata_col=None,
                   lr1=None,
                   batch_size=None,
                   N=None,
                   hidden_layers1=None,
                   hidden_layers2=None,
                   latent_layer_size1=None,
                   locate_weight_decay_rep=None,
                   locate_dropout=None,
                   locate_rep_coef=None,
                   locate_dis_coef=None,
                   rep=0,
                   skip_plots=True,
                   output_path=None,
                   quiet_mode=False,
                   LR=None,
                   latent_layer_size=None,
                   phenotype_col=None,
                   **kwargs):
    """
    Compatibility wrapper for older scripts that imported train_plot_cor directly.

    New runs should call grid_search. This wrapper keeps the old fold-level API
    available while still using the cleaned LOCATE training path.
    """
    metadata_col = metadata_col or phenotype_col
    LR = LR if LR is not None else kwargs.get("lr", lr1)
    latent_layer_size = (
        latent_layer_size
        if latent_layer_size is not None
        else kwargs.get("latent_layer_size_1", latent_layer_size1)
    )

    if metadata_col is None:
        raise ValueError("metadata_col or phenotype_col must be provided.")
    if LR is None:
        raise ValueError("LR or lr1 must be provided.")
    if latent_layer_size is None:
        raise ValueError(
            "latent_layer_size, latent_layer_size1, or latent_layer_size_1 "
            "must be provided."
        )

    data_dict, locate_kwargs_used = init_and_train(
        train_df1=train_df1,
        test_df1=test_df1,
        train_df2=train_df2,
        test_df2=test_df2,
        train_samples=train_metadata["sample"].values,
        test_samples=test_metadata["sample"].values,
        LR=LR,
        latent_layer_size=latent_layer_size,
        fold=fold,
        quiet_mode=quiet_mode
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
    dpt_dict = {}
    significant_correlations = np.nan

    if output_path:
        _create_output_dirs(output_path)
        params_string = (
            f"f-{fold}_LR-{LR}_latentlayersize-{latent_layer_size}_legacy"
        )
        pred_output_path = (
            f"{output_path}/cross_omic_predictions/{params_string}.csv"
        )
        significant_correlations = models_utils.get_omic_prediction(
            test_df2,
            data_dict["Decoded"]["test_df"],
            pred_output_path
        )
        _save_processed_outputs(
            data_dict=data_dict,
            output_path=output_path,
            params_string=params_string,
            locate_kwargs_used=locate_kwargs_used,
            train_metadata=train_metadata,
            test_metadata=test_metadata
        )

    return (
        data_dict,
        rf_dict,
        var_dict,
        loss_dict,
        dpt_dict,
        significant_correlations,
        locate_kwargs_used
    )
