"""Train an scVI model on an anndata object"""
import configargparse
import anndata
import h5py
import os
import os.path as osp
import numpy as np
import pandas as pd
import torch

import scvi  # requires `scvi-tools`

import slurm

# set a token to use for unlabeled observations
# when training semi-supervised models
UNLABELED_TOKEN = "Unlabeled"

def get_train_test(
    y: np.ndarray,
    balanced: bool = False,
) -> (np.ndarray, np.ndarray):
    """Get train/test indices"""
    if balanced:
        classes, counts = np.unique(y, return_counts=True)
        min_count = np.max([np.min(counts), 100])

        indices = []
        for c in classes:
            idx = np.random.choice(
                np.where(classes == c)[0],
                size=min_count,
                replace=sum(classes == c) < min_count,
            )
            indices.append(idx)
        indices = np.concatenate(idx)
    else:
        indices = np.arange(len(y))

    train_idx = np.random.choice(
        indices, size=int(np.floor(0.8 * len(indices))), replace=False
    ).astype(np.int)
    test_idx = np.setdiff1d(indices, train_idx).astype(np.int)

    print(f"{len(train_idx)} training examples.")
    print(f"{len(test_idx)} testing examples.")
    return train_idx, test_idx


def isinteger(x) -> bool:
    """Check if values in `x` are integers, regardless of
    dtype. Returns elementwise `bool`.
    """
    # check if X is sparse
    if type(x) == np.ndarray:
        return np.equal(np.mod(x, 1), 0)
    else:
        return np.all(np.equal(np.mod(x.data, 1), 0))


def make_scvi_command(args):
    cmd_args = [
        f"python {osp.join(args.path_to_scutil, 'scvi_ad.py')}",
        f"--path_to_h5ad {args.path_to_h5ad}",
        f"--path_to_scutil {args.path_to_scutil}",
        f"--path_to_outputs {args.path_to_outputs}",
        f"--lr {args.lr}",
        f"--n_layers {args.n_layers}",
        f"--n_hidden {args.n_hidden}",
        f"--n_latent {args.n_latent}",
        f"--n_epochs {args.n_epochs}"
    ]
    
    if args.n_epochs_patience is not None:
        cmd_args += [f"--n_epochs_patience {args.n_epochs_patience}"]
    if args.batch_groupby is not None:
        cmd_args += [f"--batch_groupby {args.batch_groupby}"]
    if args.classif_groupby is not None:
        cmd_args += [
            f"--classif_groupby {args.classif_groupby}",
            f"--n_epochs_unsupervised {args.n_epochs_unsupervised}"
        ]
        
    cmd = " ".join(cmd_args)
    return cmd


def make_parser():
    parser = configargparse.ArgParser(description="train an scVI model")
    parser.add_argument(
        "--config",
        is_config_file=True,
        required=False,
        help="path to a configuration file.",
    )
    parser.add_argument(
        "--path_to_h5ad", 
        type=str, 
        help="path to an unlabeled AnnData `.h5ad`."
    )
    parser.add_argument(
        "--path_to_scutil",
        type=str,
        help="path to the scutil library."
    )
    parser.add_argument(
        "--path_to_outputs",
        type=str,
        help="output path for scVI model and complete AnnData object.",
    )
    parser.add_argument(
        "--classif_groupby",
        type=str,
        help="class to use for semisupervised training.",
        default=None,
    )
    parser.add_argument(
        "--batch_groupby",
        type=str,
        default=None,
        help="batch key for domain integration.",
    )
    parser.add_argument(
        "--lr",
        type=float, 
        default=1e-3, 
        help="learning rate."
    )
    parser.add_argument(
        "--n_layers",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--n_hidden",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--n_latent",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--n_epochs",
        type=int,
        default=100,
        help="number of epochs to train. semisupervised epochs if using a classif_groupby.",
    )
    parser.add_argument(
        "--n_epochs_unsupervised",
        type=int,
        default=50,
        help="number of unsupervised warm-up epochs for semisupervised models.",
    )
    parser.add_argument(
        "--n_epochs_patience",
        type=int,
        default=None,
        help="epochs before early stopping. if none provided, trains for `n_epochs` but uses best model.",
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
        scvi_cmd = make_scvi_command(args)
        job = slurm.Job(
            scvi_cmd,
            name="scvi",
            out_file=osp.join(args.path_to_outputs, "scvi.out"),
            err_file=osp.join(args.path_to_outputs, "scvi.err"),
            queue="geforce",
            gpu=1,
            cpu=args.n_cpu,
            mem=(args.n_gb_mem + 1) * 1000,
            time="72:00:00",
        )
        slurm.multi_run([job], verbose=True)
        
    else:
        
        # prepare dataset
        adata = anndata.read_h5ad(args.path_to_h5ad)

        if args.classif_groupby is not None:
            if args.classif_groupby not in adata.obs.columns:
                msg = f"{args.classif_groupby} not in `adata.obs`"
                raise ValueError(msg)
            print("Performing semi-supervised training.")
            semisup = True
            # create dummy variable to allow for train/test masking
            adata.obs[args.classif_groupby + "_scanvi"] = np.array(
                adata.obs[args.classif_groupby]
            )
            train_idx, test_idx = get_train_test(y=adata.obs[args.classif_groupby])
            # set test examples to an unlabeled state
            adata.obs.loc[
                adata.obs_names[test_idx], args.classif_groupby + "_scanvi"
            ] = UNLABELED_TOKEN
            adata.obs["scanvi_train_test"] = "train"
            adata.obs.loc[adata.obs_names[test_idx], "scanvi_train_test"] = "test"
        else:
            print("Performing unsupervised training.")
            semisup = False
            class_label = None

        # check for raw counts in several locations
        if "counts" in adata.layers.keys():
            print('Found `.layers["counts"]` for raw count data.')
            layer2use = "counts"
        elif getattr(adata, "raw", None) is not None:
            print("Found `.raw` but not a counts layer.")
            print("Using `.raw` for raw counts.")
            adata.layers["counts"] = adata.raw.X
            layer2use = "counts"
        else:
            # check that .X is integers
            if not isinteger(adata.X):
                msg = ".X is not an int array and no other count array was found.\n"
                msg += 'scVI requires raw counts. Please store counts in `.layers["counts"]`.\n'
                raise ValueError(msg)
            adata.layers["counts"] = adata.X
            layer2use = "counts"

        # setup anndata
        setup_kwargs = {"layer": layer2use}
        if args.batch_groupby is not None:
            setup_kwargs["batch_key"] = args.batch_groupby

        print("Setting up AnnData...")
        scvi.data.setup_anndata(adata, **setup_kwargs)

        model_params = {
            "n_hidden": args.n_hidden,
            "n_latent": args.n_latent,
            "n_layers": args.n_layers,
        }

        # setup model
        train_kwargs = {}
        if semisup:
            scvi_model_type = scvi.model.SCANVI
            epoch_key = "n_epochs_semisupervised"
            train_kwargs["n_epochs_unsupervised"] = args.n_epochs_unsupervised
            model_params["unlabeled_category"] = UNLABELED_TOKEN
        else:
            epoch_key = "max_epochs"
            scvi_model_type = scvi.model.SCVI

        # use early stopping
        if args.n_epochs_patience is not None:
            patience = args.n_epochs_patience
        else:
            patience = args.n_epochs * 2

        estop = {
            "early_stopping_metric": "elbo",
            "save_best_state_metric": "elbo",
            "patience": patience,
            "reduce_lr_on_plateau": True,
            "threshold": 1,
            "lr_patience": patience // 2,
        }
        # scANVI train takes different kwargs for each trainer it calls
        if semisup:
            train_kwargs["unsupervised_trainer_kwargs"] = {
                "early_stopping": estop,

            }
            train_kwargs["semisupervised_trainer_kwargs"] = {
                "early_stopping": estop,
            }
        else:
            train_kwargs["early_stopping"] = estop

        model = scvi_model_type(
            adata,
            **model_params,
        )
        print("Model setup:")
        print(model)

        train_kwargs.update(
            {
                epoch_key: args.n_epochs,
            }
        )

        print("Training...")
        # train
        model.train(
            plan_kwargs = {"lr" : args.lr},
            **train_kwargs

        )

        print("Training complete.")
        # save model
        print("Saving model...")

        scvi_dir = osp.join(args.path_to_outputs, "scvi_model")
        # if not osp.exists(scvi_dir):
        #         os.mkdir(scvi_dir)
        model.save(
            scvi_dir,
        )
        print("Saving complete.")

        # extract outputs
        print("Extracting outputs...")
        print("\tExtracting latent representation")
        adata.obsm["X_scvi"] = model.get_latent_representation(adata)
        print("\tExtracting normalized expression")
        adata.layers["scvi_normalized"] = model.get_normalized_expression(
            adata,
            library_size=1e6,
        )
        # adata.layers["log1p_scvi"] = np.log1p(adata.layers["scvi_normalized"])
        adata.X = np.log1p(adata.layers["scvi_normalized"])

        if semisup:
            # get predictions for the class labels
            print("\tExtracting class predictions")
            adata.obs["C_scanvi"] = model.predict(adata)
        print("Outputs extracted.")
        # save anndata with outputs
        print("Saving AnnData with outputs to ...")
        print(f"\t{args.path_to_h5ad}")
        
        # adata.obsm = None
        adata.uns = {}
        adata.obs = adata.obs.drop(
            labels = ["_scvi_batch", "_scvi_labels"],
            axis = 1
        )
        del adata.layers["scvi_normalized"]
        adata.write_h5ad(args.path_to_h5ad)

    return


if __name__ == "__main__":
    main()
