"""Fit solo models to identify doublets.

"""
import os
import json
import shutil
import os.path as osp
import glob
import pandas as pd
from scipy import io as scio
import subprocess
import slurm
import configargparse

import numpy as np
import anndata

import io
import logging
import warnings
from contextlib import redirect_stdout
from typing import Optional, Sequence, Union

import numpy as np
import pandas as pd
from anndata import AnnData

from collections import OrderedDict
# from functools import partial
# from inspect import signature
from typing import Callable, Dict, Iterable, Literal, Optional, Union

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pyro
import pytorch_lightning as pl
import torch
from pyro.nn import PyroModule
from torch.optim.lr_scheduler import ReduceLROnPlateau

import scanpy as sc
import scvi
import scipy
import anndata
from sklearn.metrics import *
from scipy.special import softmax
from torch.utils.checkpoint import checkpoint
import os
import random

from scvi import REGISTRY_KEYS
# from scvi.autotune._types import Tunable, TunableMixin
from scvi.module import Classifier
from scvi.module.base import (
    BaseModuleClass,
    JaxBaseModuleClass,
    LossOutput,
    PyroBaseModuleClass,
    TrainStateWithState,
)
from scvi.nn import one_hot

from scvi.train._metrics import ElboMetric

from scvi.data import AnnDataManager
from scvi.data.fields import CategoricalObsField, LayerField
from scvi.dataloaders import DataSplitter
from scvi.model import PEAKVI, SCVI
from scvi.model.base import BaseModelClass
from scvi.module.base import auto_move_data
from scvi.train import ClassifierTrainingPlan, LoudEarlyStopping, TrainRunner
from scvi.utils import setup_anndata_dsp

from tqdm import tqdm

#######################
# updates to sc-solo
# by Anya Korsakova
#######################

_SCVI_LATENT_QZM = "_scvi_latent_qzm"
_SCVI_LATENT_QZV = "_scvi_latent_qzv"
_SCVI_OBSERVED_LIB_SIZE = "_scvi_observed_lib_size"

logger = logging.getLogger(__name__)

LABELS_KEY = "_solo_doub_sim"

print("pyTorch: GPU available - ", torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))


def precision_at_recall(prc, rec, value):
    idx = (np.abs(rec - value)).argmin()
    return prc[idx]


class SOLO_svi(BaseModelClass):
    """
    Doublet detection in scRNA-seq :cite:p:`Bernstein20`.

    Most users will initialize the model using the class method
    :meth:`~scvi.external.SOLO.from_scvi_model`, which takes as
    input a pre-trained :class:`~scvi.model.SCVI` object.

    Parameters
    ----------
    adata
        AnnData object that has been registered via :meth:`~scvi.model.SCVI.setup_anndata`.
        Object should contain latent representation of real cells and doublets as `adata.X`.
        Object should also be registered, using `.X` and `labels_key="_solo_doub_sim"`.
    **classifier_kwargs
        Keyword args for :class:`~scvi.module.Classifier`

    Examples
    --------
    In the case of scVI trained with multiple batches:

    >>> adata = anndata.read_h5ad(path_to_anndata)
    >>> scvi.model.SCVI.setup_anndata(adata, batch_key="batch")
    >>> vae = scvi.model.SCVI(adata)
    >>> vae.train()
    >>> solo_batch_1 = scvi.external.SOLO.from_scvi_model(vae, restrict_to_batch="batch 1")
    >>> solo_batch_1.train()
    >>> solo_batch_1.predict()

    Otherwise:

    >>> adata = anndata.read_h5ad(path_to_anndata)
    >>> scvi.model.SCVI.setup_anndata(adata)
    >>> vae = scvi.model.SCVI(adata)
    >>> vae.train()
    >>> solo = scvi.external.SOLO.from_scvi_model(vae)
    >>> solo.train()
    >>> solo.predict()

    Notes
    -----
    Solo should be trained on one lane of data at a time. An
    :class:`~scvi.model.SCVI` instance that was trained with multiple
    batches can be used as input, but Solo should be created and run
    multiple times, each with a new `restrict_to_batch` in
    :meth:`~scvi.external.SOLO.from_scvi_model`.
    """

    def __init__(
        self,
        adata: AnnData,
        **classifier_kwargs,
    ):
        # TODO, catch user warning here and logger warning
        # about non count data
        super().__init__(adata)

        self.module = Classifier(
            n_input=self.summary_stats.n_vars,
            n_labels=2,
            logits=True,
            **classifier_kwargs,
        )
        self._model_summary_string = "Solo-peakVI model"
        self.init_params_ = self._get_init_params(locals())

    @classmethod
    def from_scvi_model(
        cls,
        scvi_model: SCVI,
        adata: Optional[AnnData] = None,
        full_adata_own: Optional[AnnData] = None,
        restrict_to_batch: Optional[str] = None,
        doublet_ratio: int = 2,
        use_lib_size: bool = False,
        use_max_peaks: bool = False,
        give_mean_latent: bool = False,
        use_transposed_peaks: bool = False,
        bin_indices: Optional[dict] = None,
        known_doublets: Optional[list] = None,
        **classifier_kwargs,
    ):
        """
        Instantiate a SOLO model from an scvi model.

        Parameters
        ----------
        scvi_model
            Pre-trained model of :class:`~scvi.model.SCVI`. The
            adata object used to initialize this model should have only
            been setup with count data, and optionally a `batch_key`;
            i.e., no extra covariates or labels, etc.
        adata
            Optional anndata to use that is compatible with scvi_model.
        restrict_to_batch
            Batch category in `batch_key` used to setup adata for scvi_model
            to restrict Solo model to. This allows to train a Solo model on
            one batch of a scvi_model that was trained on multiple batches.
        doublet_ratio
            Ratio of generated doublets to produce relative to number of
            cells in adata or length of indices, if not `None`.
        **classifier_kwargs
            Keyword args for :class:`~scvi.module.Classifier`

        Returns
        -------
        SOLO model
        """
        _validate_scvi_model(scvi_model, restrict_to_batch=restrict_to_batch)
        orig_adata_manager = scvi_model.adata_manager
        orig_batch_key = orig_adata_manager.get_state_registry(
            REGISTRY_KEYS.BATCH_KEY
        ).original_key
        orig_labels_key = orig_adata_manager.get_state_registry(
            REGISTRY_KEYS.LABELS_KEY
        ).original_key

        if adata is not None:
            adata_manager = orig_adata_manager.transfer_fields(adata)
            cls.register_manager(adata_manager)
        else:
            adata_manager = orig_adata_manager
        adata = adata_manager.adata

        if restrict_to_batch is not None:
            batch_mask = adata.obs[orig_batch_key] == restrict_to_batch
            if np.sum(batch_mask) == 0:
                raise ValueError(
                    "Batch category given to restrict_to_batch not found.\n"
                    + "Available categories: {}".format(
                        adata.obs[orig_batch_key].astype("category").cat.categories
                    )
                )
            # indices in adata with restrict_to_batch category
            batch_indices = np.where(batch_mask)[0]
        else:
            # use all indices
            batch_indices = None

        # anndata with only generated doublets
        doublet_adata = cls.create_doublets(
            adata_manager,
            indices=batch_indices,
            doublet_ratio=doublet_ratio,
            known_doublets=known_doublets,
        )
        # if scvi wasn't trained with batch correction having the
        # zeros here does nothing.
        doublet_adata.obs[orig_batch_key] = (
            restrict_to_batch if restrict_to_batch is not None else 0
        )

        # Create dummy labels column set to first label in adata (does not affect inference).
        dummy_label = orig_adata_manager.get_state_registry(
            REGISTRY_KEYS.LABELS_KEY
        ).categorical_mapping[0]
        doublet_adata.obs[orig_labels_key] = dummy_label

        # if model is using observed lib size, needs to get lib sample
        # which is just observed lib size on log scale
        # give_mean_lib = not scvi_model.module.use_observed_lib_size

        # get latent representations and make input anndata
        latent_rep = scvi_model.get_latent_representation(
            adata, give_mean=give_mean_latent, indices=batch_indices
        )
        lib_size = np.array(adata.X.sum(axis=1))
        # max_peaks = adata.X.max(axis=1).toarray()
        # adata_df = pd.DataFrame.sparse.from_spmatrix(adata.X)
        # df_3 = adata_df >= 3
        # peaks_3 = np.expand_dims(np.array(df_3.sum(axis=1)), axis=1)
        # df_4 = adata_df >= 4
        # peaks_4 = np.expand_dims(np.array(df_4.sum(axis=1)), axis=1)
        # df_5 = adata_df >= 5
        # peaks_5 = np.expand_dims(np.array(df_5.sum(axis=1)), axis=1)

        latent_adata = latent_rep
        if use_lib_size:
            latent_rep = np.concatenate([latent_rep, np.log(lib_size)], axis=1)
        # if use_max_peaks:
        #     latent_rep = np.concatenate([latent_rep, np.log(max_peaks)], axis=1)
        # if use_transposed_peaks:
        #     latent_rep = np.concatenate(
        #         [latent_rep, np.log(peaks_3), np.log(peaks_4)], axis=1
        #     )

        latent_adata = AnnData(latent_rep)
        latent_adata.obs[LABELS_KEY] = "singlet"
        orig_obs_names = adata.obs_names
        latent_adata.obs_names = (
            orig_obs_names[batch_indices]
            if batch_indices is not None
            else orig_obs_names
        )

        # logger.info("Creating doublets, preparing SOLO-peakVI model.")
        logger.info("Creating doublets, preparing SOLO model.")
        f = io.StringIO()
        with redirect_stdout(f):
            doublet_latent_rep = scvi_model.get_latent_representation(
                doublet_adata, give_mean=give_mean_latent
            )
            doublet_lib_size = np.array(doublet_adata.X.sum(axis=1))
            # max_peaks = doublet_adata.X.max(axis=1).toarray()
            # adata_df = pd.DataFrame.sparse.from_spmatrix(doublet_adata.X)
            # df_3 = adata_df >= 3
            # peaks_3 = np.expand_dims(np.array(df_3.sum(axis=1)), axis=1)
            # df_4 = adata_df >= 4
            # peaks_4 = np.expand_dims(np.array(df_4.sum(axis=1)), axis=1)
            # df_5 = adata_df >= 5
            # peaks_5 = np.expand_dims(np.array(df_5.sum(axis=1)), axis=1)

            if use_lib_size:
                doublet_latent_rep = np.concatenate(
                    [
                        doublet_latent_rep,
                        np.log(doublet_lib_size),
                    ],
                    axis=1,
                )
            # if use_max_peaks:
            #     doublet_latent_rep = np.concatenate(
            #         [
            #             doublet_latent_rep,
            #             np.log(max_peaks),
            #         ],
            #         axis=1,
            #     )
            # if use_transposed_peaks:
            #     latent_rep = np.concatenate(
            #         [doublet_latent_rep, np.log(peaks_3), np.log(peaks_4)], axis=1
            #     )

            doublet_adata = AnnData(doublet_latent_rep)

            doublet_adata.obs[LABELS_KEY] = "doublet"

            if full_adata_own is not None:
                full_adata = full_adata_own
            else:
                full_adata = latent_adata.concatenate(doublet_adata)
            cls.setup_anndata(full_adata, labels_key=LABELS_KEY)
        return cls(full_adata, **classifier_kwargs)

    @classmethod
    def create_doublets(
        cls,
        adata_manager: AnnDataManager,
        doublet_ratio: int,
        indices: Optional[Sequence[int]] = None,
        indices_parent: Optional[Sequence[int]] = None,
        known_doublets: Optional[list] = None,
        seed: int = 1,
    ) -> AnnData:
        """Simulate doublets.

        Parameters
        ----------
        adata
            AnnData object setup with setup_anndata.
        doublet_ratio
            Ratio of generated doublets to produce relative to number of
            cells in adata or length of indices, if not `None`.
        indices
            Indices of cells in adata to use. If `None`, all cells are used.
        seed
            Seed for reproducibility
        """
        adata = adata_manager.adata
        n_obs = adata.n_obs if indices is None else len(indices)
        num_doublets = doublet_ratio * n_obs

        # counts can be in many locations, this uses where it was registered in setup
        x = adata_manager.get_from_registry(REGISTRY_KEYS.X_KEY)
        if indices is not None:
            x = x[indices]

        random_state = np.random.RandomState(seed=seed)
        if known_doublets is not None:
            parents_to_choose = np.array(
                [x for x in np.arange(n_obs) if x not in known_doublets]
            )
            parent_inds = random_state.choice(parents_to_choose, size=(num_doublets, 2))
        else:
            parent_inds = random_state.choice(n_obs, size=(num_doublets, 2))
        doublets = x[parent_inds[:, 0]] + x[parent_inds[:, 1]]

        doublets_ad = AnnData(doublets)
        doublets_ad.var_names = adata.var_names
        doublets_ad.obs_names = [f"sim_doublet_{i}" for i in range(num_doublets)]

        # if adata setup with a layer, need to add layer to doublets adata
        layer = adata_manager.data_registry[REGISTRY_KEYS.X_KEY].attr_key
        if layer is not None:
            doublets_ad.layers[layer] = doublets

        return doublets_ad

    def train(
        self,
        max_epochs: int = 400,
        lr: float = 1e-3,
        use_gpu: Optional[Union[str, int, bool]] = None,
        train_size: float = 0.9,
        validation_size: Optional[float] = None,
        batch_size: int = 128,
        plan_kwargs: Optional[dict] = None,
        early_stopping: bool = True,
        early_stopping_patience: int = 30,
        early_stopping_min_delta: float = 0.0,
        **kwargs,
    ):
        """
        Trains the model.

        Parameters
        ----------
        max_epochs
            Number of epochs to train for
        lr
            Learning rate for optimization.
        use_gpu
            Use default GPU if available (if None or True), or index of GPU to use (if int),
            or name of GPU (if str, e.g., `'cuda:0'`), or use CPU (if False).
        train_size
            Size of training set in the range [0.0, 1.0].
        validation_size
            Size of the test set. If `None`, defaults to 1 - `train_size`. If
            `train_size + validation_size < 1`, the remaining cells belong to a test set.
        batch_size
            Minibatch size to use during training.
        plan_kwargs
            Keyword args for :class:`~scvi.train.ClassifierTrainingPlan`. Keyword arguments passed to
        early_stopping
            Adds callback for early stopping on validation_loss
        early_stopping_patience
            Number of times early stopping metric can not improve over early_stopping_min_delta
        early_stopping_min_delta
            Threshold for counting an epoch torwards patience
            `train()` will overwrite values present in `plan_kwargs`, when appropriate.
        **kwargs
            Other keyword args for :class:`~scvi.train.Trainer`.
        """
        update_dict = {
            "lr": lr,
        }
        if plan_kwargs is not None:
            plan_kwargs.update(update_dict)
        else:
            plan_kwargs = update_dict

        if early_stopping:
            early_stopping_callback = [
                LoudEarlyStopping(
                    monitor="validation_loss" if train_size != 1.0 else "train_loss",
                    min_delta=early_stopping_min_delta,
                    patience=early_stopping_patience,
                    mode="min",
                )
            ]
            if "callbacks" in kwargs:
                kwargs["callbacks"] += early_stopping_callback
            else:
                kwargs["callbacks"] = early_stopping_callback
            kwargs["check_val_every_n_epoch"] = 1

        if max_epochs is None:
            n_cells = self.adata.n_obs
            max_epochs = int(np.min([round((20000 / n_cells) * 400), 400]))

        plan_kwargs = plan_kwargs if isinstance(plan_kwargs, dict) else dict()

        data_splitter = DataSplitter(
            self.adata_manager,
            train_size=train_size,
            validation_size=validation_size,
            batch_size=batch_size,
            # use_gpu=use_gpu,
        )
        training_plan = ClassifierTrainingPlan(self.module, **plan_kwargs)
        runner = TrainRunner(
            self,
            training_plan=training_plan,
            data_splitter=data_splitter,
            max_epochs=max_epochs,
            # use_gpu=use_gpu,
            **kwargs,
        )
        return runner()

    @torch.inference_mode()
    def predict(
        self, soft: bool = True, include_simulated_doublets: bool = False
    ) -> pd.DataFrame:
        """
        Return doublet predictions.

        Parameters
        ----------
        soft
            Return probabilities instead of class label
        include_simulated_doublets
            Return probabilities for simulated doublets as well.

        Returns
        -------
        DataFrame with prediction, index corresponding to cell barcode.
        """
        adata = self._validate_anndata(None)

        scdl = self._make_data_loader(
            adata=adata,
        )

        @auto_move_data
        def auto_forward(module, x):
            return module(x)

        y_pred = []
        for _, tensors in enumerate(scdl):
            x = tensors[REGISTRY_KEYS.X_KEY]
            pred = auto_forward(self.module, x)
            y_pred.append(pred.cpu())

        y_pred = torch.cat(y_pred).numpy()

        label = self.adata.obs["_solo_doub_sim"].values.ravel()
        mask = label == "singlet" if not include_simulated_doublets else slice(None)

        preds = y_pred[mask]

        cols = self.adata_manager.get_state_registry(
            REGISTRY_KEYS.LABELS_KEY
        ).categorical_mapping
        preds_df = pd.DataFrame(preds, columns=cols, index=self.adata.obs_names[mask])

        if not soft:
            preds_df = preds_df.idxmax(axis=1)

        return preds_df

    @classmethod
    @setup_anndata_dsp.dedent
    def setup_anndata(
        cls,
        adata: AnnData,
        labels_key: Optional[str] = None,
        layer: Optional[str] = None,
        **kwargs,
    ):
        """
        #         %(summary)s.

                Parameters
                ----------
        #         %(param_labels_key)s
        #         %(param_layer)s
        """
        setup_method_args = cls._get_setup_method_args(**locals())
        anndata_fields = [
            LayerField(REGISTRY_KEYS.X_KEY, layer, is_count_data=False),
            CategoricalObsField(REGISTRY_KEYS.LABELS_KEY, labels_key),
        ]
        adata_manager = AnnDataManager(
            fields=anndata_fields, setup_method_args=setup_method_args
        )
        adata_manager.register_fields(adata, **kwargs)
        cls.register_manager(adata_manager)


def _validate_scvi_model(scvi_model: SCVI, restrict_to_batch: str):
    if scvi_model.summary_stats.n_batch > 1 and restrict_to_batch is None:
        warnings.warn(
            "Solo should only be trained on one lane of data using `restrict_to_batch`. Performance may suffer.",
            UserWarning,
        )

#######################

def make_parser():
    parser = configargparse.ArgParser(
        description="Fit solo models to identify doublets."
    )
    parser.add_argument(
        "--config",
        type=str,
        is_config_file=True,
        required=False,
        help="path to a configuration file.",
    )
    parser.add_argument(
        "--path_to_h5ad", 
        type=str, 
        help="path to the output, concatenated h5ad file."
    )
    parser.add_argument(
        "--out_path", 
        type=str, 
        required=True, 
        help="path for h5ad outputs."
    )
    parser.add_argument(
        "--subset_barcodes",
        action="store_true",
        help="use cell_barcode flag to only fit model to data which passed empty droplet criteria.",
        default = False,
        required = False
    )   
    parser.add_argument(
        "--rm_doublets",
        action="store_true",
        help="remove doublets from saved h5ad object.",
        default = False,
        required = False
    )
    parser.add_argument(
        "--scvi_model", 
        type=str, 
        help="path to the scvi model directory for initialization.",
        default = None,
        required = False
    )
    parser.add_argument(
        "--layer", 
        type=str, 
        help="layer in h5ad object used for training scvi_model.",
        default = None,
        required = False
    )
    parser.add_argument(
        "--batch_ID",
        type=str,
        help="column in h5ad object corresponeding to batch for scvi_model.",
        default = None,
        required = False
    )
    
    # Params for VAE Architecture
    parser.add_argument(
        "--n_hidden",
        type=int,
        default=128,
        help="number of nodes per hidden layer in baseline VAE.",
        required=False
    )
    parser.add_argument(
        "--n_latent",
        type=int,
        default=16,
        help="dimensionality of the latent space in baseline VAE.",
        required=False
    )
    parser.add_argument(
        "--dropout_rate",
        type = float,
        default = 0.1,
        help="dropout rate for neural networks in baseline VAE.",
        required=False
    )
    
    # Params for VAE training
    parser.add_argument(
        "--max_epochs",
        type=int,
        default=100,
        help="the maximum number of epochs to train the baseline VAE.",
        required=False
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=0.001,
        help="learning rate used for optimization.",
        required=False
    )
    # Params for doublet classifier
    parser.add_argument(
        "--cl_layers",
        type=int,
        default=1,
        help="number of nodes for classification of doublets.",
        required=False
    )
    parser.add_argument(
        "--cl_latent",
        type=int,
        default=16,
        help="dimensionality of the latent space of doublet classifier.",
        required=False
    )
    parser.add_argument(
        "--valid_pct",
        type=float,
        default=0.1,
        help="Fraction of data used for validation  in the range [0.0, 1.0].",
        required=False
    )
    parser.add_argument(
        "--pct_doublets",
        type=float,
        default=0.10,
        help="expected fraction of cells that are doublets, for example 10%.",
        required=False
    )
    parser.add_argument(
        "--doublet_ratio",
        type=int,
        default=2,
        help="proportion of doublets to single cells in model training.",
        required=False
    )
    parser.add_argument(
        "--max_epochs_solo",
        type=int,
        default=10,
        help="the maximum number of epochs to train the doublet classifier.",
        required=False
    )
    # Meta Learning options
    parser.add_argument(
        "--n_ensemble",
        type=int,
        default=1,
        help="number of models to train before calculating average doublet score.",
        required=False
    )
    parser.add_argument(
        "--iterative",
        action="store_true",
        help="to improve prediction, retain model excluding predicted doublets and update predictions.",
        default = False,
        required = False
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
        help="number of GBs of memory for alignment via slurm.",
        required=False
    )
    return parser


def call_doublets(
    doublet_scores,
    barcodes,
    n_cells,
    pct_doublets = 0.10
):
    raw_scores = [df.values for df in doublet_scores]

    if len(raw_scores) > 1:
        mean_score = np.mean(raw_scores, axis = 0)
    else:
        mean_score = raw_scores[0]

    scores_df = pd.DataFrame(
        {
            "barcode": barcodes,
            "doublet_probability": mean_score[:, 0],
            "doublet_softmax": mean_score[:, 1]
        }
    )
    
    n_doublets = int(n_cells * pct_doublets)
    k = n_cells - n_doublets
    thr = np.partition(np.array(scores_df["doublet_softmax"]), k)[k]
    scores_df["doublet_binary"] = scores_df["doublet_softmax"] >= thr
 
    return scores_df


def doublet_model(
    args,
    adata,
    batch,
    n_cells,
    vae,
    known_doublets = None
):
    classifier_params = {
        'n_layers' : args.cl_layers,
        'n_hidden' : args.cl_latent
    }
    batch_size = 128

    scores = []
    for i in range(args.n_ensemble):
        seed = random.randint(0, 10000)
        scvi.settings.seed = seed
        scvi.model.SCVI.setup_anndata(
            adata, 
            batch_key = args.batch_ID,
            layer = args.layer
        )

        solo = SOLO_svi.from_scvi_model(
            scvi_model = vae,
            adata = adata,
            restrict_to_batch = batch,
            doublet_ratio = args.doublet_ratio,
            use_lib_size = False,
            give_mean_latent = False,
            known_doublets = known_doublets,
            **classifier_params
        )
        
        # if n_cells modulo batch_size leaves a 
        # final batch of size one this will throw an error
        # to avoid this catch error, update batch_size, 
        # and retry
        while True:
            try:
                solo.train(
                    max_epochs = args.max_epochs_solo,
                    lr = args.learning_rate,
                    validation_size = args.valid_pct,
                    batch_size = batch_size
                )
                break
            except:
                print("training failed, updating batch_size and retrying")
                batch_size += 16
            
        predictions = solo.predict(include_simulated_doublets=True)[['doublet']]
        predictions.columns = [f"probability_{i}"]
        predictions[f"softmax_{i}"] = softmax(predictions)
        predictions = predictions.iloc[:n_cells]
        barcodes = predictions.index

        scores += [predictions]

    scores = call_doublets(
        scores,
        barcodes.tolist(),
        n_cells, 
        args.pct_doublets
    )

    return scores


def score_doublets(
    args,
    adata,
    vae,
    n_cells, 
    batch = None
):

    doublet_scores = doublet_model(
        args,
        adata = adata,
        batch = batch,
        n_cells = n_cells,
        vae = vae
    )

    if args.iterative:
        is_doublet = np.array(doublet_scores['doublet_binary'])
        ind_likely_doublets = list(np.where(is_doublet)[0])
        
        doublet_scores = doublet_model(
            args,
            adata = adata,
            batch = batch,
            n_cells = n_cells,
            vae = vae,
            known_doublets = ind_likely_doublets
        )

    return doublet_scores


def main():
    parser = make_parser()
    args = parser.parse_args()

    adata = anndata.read_h5ad(args.path_to_h5ad)
    
    if args.subset_barcodes and 'cell_barcode' in adata.obs.columns:
        adata_full = adata
        adata = adata[adata.obs.cell_barcode]
        adata = adata.copy()

    if args.scvi_model is not None:
        vae = scvi.model.SCVI.load(args.scvi_model, adata = adata)
    else:
        scvi.model.SCVI.setup_anndata(
            adata,
            layer = args.layer,
            batch_key = args.batch_ID
        )
        vae = scvi.model.SCVI(
            adata,
            n_hidden = args.n_hidden,
            n_latent = args.n_latent,
            n_layers = 1,
            dropout_rate = args.dropout_rate,
            gene_likelihood = "nb"
        )
        estop = {
            "early_stopping_metric": "elbo",
            "save_best_state_metric": "elbo",
            "reduce_lr_on_plateau": True,
            "patience": 50,
            "lr_patience": 20,
            "threshold": 0,
        }
        vae.train(
            max_epochs = args.max_epochs,
            plan_kwargs = {"lr" : args.learning_rate},
            early_stopping = estop
        )
        vae.save(osp.join(args.out_path, "scsolo_model"), overwrite = True)
        
    if args.batch_ID is not None:
        batches = list(adata.obs[args.batch_ID].unique())
        batch_cells = adata.obs[args.batch_ID].value_counts().to_dict()
        batch_scores = []
        
        for i, batch in enumerate(batches):
                
            print(f'fitting sc-solo model on batch {i} out of {len(batches)}')
            print('----------------------------------------')
                
            n_cells = batch_cells[batch]
            doublet_scores = score_doublets(
                args = args,
                adata = adata,
                vae = vae,
                n_cells = batch_cells[batch],
                batch = batch
            )
            batch_scores += [doublet_scores]
        
        all_scores = pd.concat(batch_scores, axis = 0)
        # TODO: check if this is necessary when running without batches
        sanitize_barcode = lambda x: '-'.join(x.split('-')[:-1])
        all_scores['barcode'] = all_scores.barcode.apply(sanitize_barcode)
        
    else:
        print(f'fitting sc-solo model')
        print('----------------------------------------')
            
        all_scores = score_doublets(
            args = args,
            adata = adata,
            vae = vae,
            n_cells = adata.shape[0]
        )
    
    all_scores = all_scores.set_index('barcode')
    adata.obs = pd.concat([adata.obs, all_scores.loc[adata.obs_names]], axis = 1)
    
    if args.subset_barcodes:
        scores = adata.obs[['doublet_probability', 'doublet_softmax', 'doublet_binary']]
        adata_full.obs = pd.merge(adata_full.obs, scores, how = 'left', left_index = True, right_index = True)
        
        adata_full.obs.loc[pd.isna(adata_full.obs['doublet_probability']), 'doublet_probability'] = 0
        adata_full.obs.loc[pd.isna(adata_full.obs['doublet_softmax']), 'doublet_softmax'] = 0
        adata_full.obs.loc[pd.isna(adata_full.obs['doublet_binary']), 'doublet_binary'] = False
        adata_full.obs = adata_full.obs.infer_objects()
        adata = adata_full
    
    if args.rm_doublets:
        print("removing doublets from anndata")
        adata = adata[~adata.obs.doublet_binary]
    
    adata.write_h5ad(args.path_to_h5ad)

    return

if __name__ == "__main__":
    main()
    