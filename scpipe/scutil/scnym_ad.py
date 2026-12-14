"""Annotate a single cell experiment using scNym models"""
import os
import os.path as osp
import configargparse
import requests
import json

import numpy as np
import pandas as pd
import scanpy as sc
import anndata
import pickle

import slurm

# try to import a specialty package
try:
    import scnym
except ImportError:
    # raise an ImportError with installation instructions
    # if the import fails
    print("Failed to import `scnym`.")
    print("Please install `scnym` with `$ pip install scnym`.")


def fetch_valid_keys() -> (dict, dict):
    """Fetch available cell atlas references and
    pretrained model weights from a GCS bucket.

    Returns
    -------
    pretrained_weights : dict
        keys species, values links to weights.
    reference_dict : dict
        keys species, values links to references.
    """
    # grab valid arguments for pre-trained cell atlas references
    # from a google cloud JSON table
    try:
        reference_dict = json.loads(requests.get(scnym.api.REFERENCE_JSON).text)
    except requests.exceptions.ConnectionError:
        print("Could not download reference cell atlas listing from:")
        print(f"\t{scnym.api.REFERENCE_JSON}")
        print("Loading cell atlases failed.")

    # grab valid pretrained models
    try:
        pretrained_weights = json.loads(
            requests.get(scnym.api.WEIGHTS_JSON).text,
        )
    except requests.exceptions.ConnectionError:
        print("Could not download pretrained weighs listing from:")
        print(f"\t{scnym.api.WEIGHTS_JSON}")
        print("Loading pretrained models failed.")
    return pretrained_weights, reference_dict

def make_scnym_cmd(args):
    cmd_args = [
        "python",
        osp.join(args.path_to_scutil, "scnym_ad.py"),
        f"--path_to_h5ad {args.path_to_h5ad}",
        f"--source {args.source}",
        f"--path_to_outputs {args.path_to_outputs}",
        f"--training_config {args.training_config}",
        f"--groupby {args.groupby}",
        f"--key_added {args.key_added}"
    ]
    
    cmd = " ".join(cmd_args)
    return cmd
        
#################################
# data loading
#################################


def load_data(
    *,
    data: str,
) -> anndata.AnnData:
    """Load AnnData object and perform sanity checking.

    Parameters
    ----------
    data : str
        path to an AnnData `.h5ad`.

    Returns
    -------
    adata : anndata.AnnData
        [Cells, Genes] object.
    """
    if osp.splitext(data)[1] != ".h5ad":
        raise ValueError("data %s is not an `.h5ad` file." % osp.basename(args.path_to_h5ad))
    adata = anndata.read_h5ad(data)

    return adata


##########################################
# main
##########################################


def make_parser():
    """Define a `configargparse.ArgParser`.

    Notes
    -----
    The `ArgParser` object serves as a high-level abstraction for building
    command line interfaces. We define valid arguments for the parser using
    `.add_argument` and subsequently parse these arguments into a namespace
    object using the `.parse_args()` mathod.

    We build the parser in the `make_parser()` function so that `scpipe`
    can easily import the parser and check the validity of arguments provided
    in a pipeline configuration file against the accepted arguments in the
    relevant module.
    """
    parser = configargparse.ArgParser(
        description="Annotate single cell experiments using scNym models.",
    )
    # we always allow for a config as the first argument
    # the `config` file can be a JSON or YAML containing
    # key:value pairs corresponding to other CLI valid arguments
    parser.add_argument(
        "--config",
        is_config_file=True,
        required=False,
        help="path to a configuration file.",
    )
    parser.add_argument(
        "--path_to_scutil",
        type=str,
        help="path to the scutil library."
    )
    parser.add_argument(
        "--path_to_h5ad", 
        type=str, 
        help="path to an unlabeled AnnData `.h5ad`."
    )
    # for `scpipe` modules, `--path_to_outputs` specifies an output directory for saving additional
    # information outside the augmented anndata object
    parser.add_argument(
        "--path_to_outputs",
        type=str,
        required=True,
        help="output path for a copy of the filtered AnnData object. if `None`, performs the operation in-place.",
    )
    # `--source` specifies the source data for `scnym` annotations.
    # here, we allow options for training a new `scnym` model, or using
    # a pretrained model.
    # build up the source help string over multiple lines to avoid long lines
    source_help = "path to an annotated h5ad for training\n"
    source_help += "OR path to a pretrained model directory\n"
    source_help += 'OR the name of cell atlas for semi-supervised training {"human", "mouse", "rat"}\n'
    source_help += 'OR the name of a pretrained model in {"pretrained_human", "pretrained_mouse", "pretrained_rat"}.'
    parser.add_argument(
        "--source",
        type=str,
        help=source_help,
        required=False,
        default = None
    )
    # optional arguments if we're training a new model
    training_config_help = "configuration mode for training a new scNym model.\n"
    training_config_help += 'one of {"no_new_identity", "new_identity_discovery"}.'
    parser.add_argument(
        "--training_config",
        type=str,
        default="no_new_identity",
        help=training_config_help,
    )
    # if we train a new model, we need to know where users are storing the annotations
    # of interest. we capture this in the `scpipe` standard `--groupby` argument.
    parser.add_argument(
        "--groupby",
        type=str,
        default="annotations",
        help="if training a new model, key in `source.obs` containing annotations for training.",
    )
    parser.add_argument(
        "--key_added",
        type=str,
        default="scNym",
        help="key added to `data.obs` containing scNym predictions.",
    )  
    parser.add_argument(
        "--use_slurm",
        action="store_true",
        help="run jobs through a slurm scheduler. if `False`, runs locally.",
        required=False
    )
    parser.add_argument(
        "--n_cpu",
        type=int,
        default=4,
        help="number of CPUs per sample for alignment via slurm.",
        required=False
    )
    parser.add_argument(
        "--n_gb_mem",
        type=int,
        default=64,
        help="number of GBs of memory per sample for alignment via slurm.",
        required=False
    )
    
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    
    if args.use_slurm:
        scnym_cmd = make_scnym_cmd(args)
        job = slurm.Job(
            scnym_cmd,
            name="scnym",
            out_file=osp.join(args.path_to_outputs, "scnym_slurm.out"),
            err_file=osp.join(args.path_to_outputs, "scnym_slurm.err"),
            queue="geforce",
            gpu=1,
            cpu=args.n_cpu,
            mem=(args.n_gb_mem + 1) * 1000,
            time="72:00:00",
        )
        slurm.multi_run([job], verbose=True)
        
    else:
        # load target data
        # we will predict annotations for this dataset
        adata = load_data(data=args.path_to_h5ad)

        # make the output directory if it does not exist
        os.makedirs(args.path_to_outputs, exist_ok=True)
        
        scnym_dir = osp.join(
            args.path_to_outputs,
            "scnym_model"
        )
        if not osp.isdir(scnym_dir):
            scnym_path_to_outputs = scnym_dir
        else:
            i = 1
            scnym_base = scnym_dir
            while osp.isdir(scnym_dir):
                scnym_dir = f"{scnym_base}_{i}"
                i += 1
            scnym_path_to_outputs = scnym_dir

        # get valid argument keys from GCS
        pretrained_weights, reference_dict = fetch_valid_keys()

        ##########################################
        # model training
        ##########################################

        # parse the argument passed for `--source` to determine
        # if we need to train a new model
        
        if args.source is None:
            # partially labeled adata. Unlabeled key in groupby column should match scnym.api.UNLABELED_TOKEN
            joint_ad = adata
        elif osp.splitext(args.source)[1] == ".h5ad":
            # a new training dataset has been provided

            # load training set
            source_ad = load_data(data=args.source)

            # check that the annotations are present
            if args.groupby not in source_ad.obs.columns.tolist():
                msg = f"{args.groupby} is not in `source.obs`.\n"
                msg += "must provide a valid annotation key.\n"
                msg += f"{source_ad.obs.columns}"
                raise ValueError(msg)

            # set the annotation column of the target data
            # to the "unlabeled" token value for semi-supervised training
            adata.obs[args.groupby] = scnym.api.UNLABELED_TOKEN

            joint_ad = anndata.concat(
                [
                    adata,
                    source_ad
                ]
            )
        elif args.source in reference_dict.keys():
            # the name of a cell atlas reference dataset was provided for training
            joint_ad = scnym.api.atlas2target(
                adata=adata,
                species=args.source,
                key_added=args.groupby,
            )
        elif osp.isdir(args.source):
            # we do not need to train a new model
            joint_ad = None


        if joint_ad is not None:

            # we will train a new model
            scnym.api.scnym_api(
                adata=joint_ad,
                task="train",
                groupby=args.groupby,
                out_path=scnym_path_to_outputs,
                config=args.training_config,
                key_added="scNym",
            )

        ##########################################
        # model prediction
        ##########################################

        if args.source is not None and osp.isdir(args.source):
            # a pre-trained model has been specified
            # check that a pre-trained scnym model is in the source
            # directory
            if osp.exists(osp.join(args.source, "scnym_train_results.pkl")):
                # load the scNym model training results
                f = open(osp.join(args.source, "scnym_train_results.pkl"), "rb")
                train_results = pickle.load(f)
                f.close()
            else:
                # throw an error
                msg = f"directory {args.source} does not contain a trained scNym model."
                raise ValueError(msg)

            trained_model = args.source

        elif args.source is not None and "pretrained_" in args.source:
            # check that the pretrained argument matches an available model
            # by parsing the species suffix
            species = args.source.split("pretrained_")[1]
            if species not in pretrained_weights.keys():
                # if the species isn't available, we throw an error
                msg = f"{species} is not a valid pretrained model."
                raise ValueError(species)

            trained_model = args.source

        else:
            # use the model that was just trained
            trained_model = scnym_dir
            
        # predict
        scnym.api.scnym_api(
            adata=adata,
            task="predict",
            trained_model=trained_model,
            key_added=args.key_added,
            config=args.training_config,
            out_path=scnym_path_to_outputs,
        )
        
        # rename scnym representation
        adata.obsm[f'X_{args.key_added}'] = adata.obsm['X_scnym'].copy()
        del adata.obsm['X_scnym']

        ##########################################
        # save results
        ##########################################

        save_path = osp.join(
            args.path_to_outputs,
            osp.basename(args.path_to_h5ad),
        )
        print(f"Saving the augmented dataset to {save_path}.")
        adata.write_h5ad(save_path)

        # update h5ad in place
        print("Saving in place...")
        adata.write_h5ad(args.path_to_h5ad)

    return


if __name__ == "__main__":
    main()
