
"""
IBD Data from Franzosa et al. Training Pipeline

This script provides a command-line interface for training the baseline models used
for comparison against the main methods on IBD (Inflammatory Bowel Disease)
multi-omic data, specifically microbiome and metabolome data with fecal calprotectin
as the target phenotype.

The script supports only two baseline model architectures: 'l' (LOCATE) and
'f' (MOFA+).

Each model performs hyperparameter grid search with cross-validation and evaluates the performance across multiple repetitions.

Usage:
    python ibd_train_all_models.py --model <model_name>

Example:
    python ibd_train_all_models.py --model l
    python ibd_train_all_models.py --model f
"""

import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import argparse
import l
import f
import analysis.paper_data.ibd_data_utils as ibd_data_utils

def parse_args():
    """
    Parse command line arguments to select the model to run.
    :return: The selected model as a string.
    """
    # Initialize the argument parser
    parser = argparse.ArgumentParser(description="A script that runs a specified model.")

    # Add arguments
    parser.add_argument('--model', type=str, required=True, 
                        choices=['l', 'f'],
                        help="The model to use. Choose from: 'l', 'f'.")

    # Parse the arguments
    args = parser.parse_args()
    return args.model
    


def main():

    model =  parse_args()

    params_for_locate = {
        'n_folds': [5],
        'LR': [0.001, 0.0001], # Learning rate for the single network
        'latent_layer_size': [16, 32], # Size of the latent layer
    }

    params_for_mofa = {
        'n_folds': [5],
        'latent_layer_size': [16, 32], # Size of the latent layer
    }


    omic1 = "microbiome"
    omic2 = "metabolome"
    phenotype_col = "Fecal.Calprotectin"
    run_identifier = "ibd"  # Identifier for the run, can be used to save results in a specific folder
    output_path = "."
    num_processes = 10
    quiet_mode = True
    same_hyperparameters = True

    if model == 'l':

        l.grid_search(param_grid=params_for_locate,
                    get_data_func=ibd_data_utils.get_data,
                    omic1=omic1,
                    omic2=omic2,
                    phenotype_col=phenotype_col,
                    output_path=output_path,
                    run_identifier=run_identifier,
                    num_processes=num_processes,
                    quiet_mode = quiet_mode)
        
    elif model == 'f':
        f.grid_search(param_grid=params_for_mofa,
                    get_data_func=ibd_data_utils.get_data,
                    omic1=omic1,
                    omic2=omic2,
                    phenotype_col=phenotype_col,
                    output_path=output_path,
                    run_identifier=run_identifier,
                    num_processes=num_processes,
                    quiet_mode = quiet_mode)

    

if __name__ == "__main__":
    main()
