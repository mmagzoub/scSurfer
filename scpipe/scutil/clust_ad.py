"""Perform community detection for clustering on a single cell experiment"""
import anndata
import scanpy as sc
import numpy as np
import pandas as pd
import os
import os.path as osp
import configargparse
from typing import Callable

from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.metrics import calinski_harabasz_score
import matplotlib.pyplot as plt

################################################
# define valid parameter values
################################################

COMMUNITY_DETECTION_METHODS = {
    "leiden": sc.tl.leiden,
    "louvain": sc.tl.louvain,
}

VALIDITY_METRICS = {
    "silhouette": silhouette_score,
    "vrc": calinski_harabasz_score,
    "calinksi_harabasz": calinski_harabasz_score,
}

# set allowed latent spaces and define plotting fxns
LATENTS = {
    "pca": sc.pl.pca,
    "tsne": sc.pl.tsne,
    "umap": sc.pl.umap,
}


def check_params(args) -> None:
    """Parse arguments to check for invalid values early on."""
    if args.method.lower() not in COMMUNITY_DETECTION_METHODS.keys():
        msg = f"{args.method} is not a valid method.\n"
        msg += f"must be one of {COMMUNITY_DETECTION_METHODS.keys()}."
        raise ValueError(msg)

    if args.validity_metric.lower() not in VALIDITY_METRICS.keys():
        msg = f"{args.validity_metric} is an invalid validity metric.\n"
        msg += f"must be one of {VALIDITY_METRICS.keys()}."
        raise ValueError(msg)

    if args.plot_latent not in LATENTS.keys():
        msg = f"{args.plot_latent} is not a valid latent space for plotting."
        msg += f"must be one of {LATENTS.keys()}."
        raise ValueError(msg)

    return


################################################
# data import
################################################


def load_data(
    *,
    data: str,
) -> anndata.AnnData:
    """
    Load AnnData object and perform sanity checking.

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
        raise ValueError("data %s is not an `.h5ad` file." % osp.basename(args.data))
    adata = anndata.read_h5ad(data)

    return adata


################################################
# community detection
################################################


def build_nn_graph(
    adata: anndata.AnnData,
    nn_representation: str,
) -> anndata.AnnData:
    """
    Build a nearest neighbor graph using a specified representation.

    Parameters
    ----------
    adata : anndata.AnnData
        [Cells, Genes]. must contain `.obsm[nn_representation]`.
    nn_representation : str
        key in `.obsm` to use for nearest neighbor graph construction.

    Returns
    -------
    adata : anndata.AnnData
        [Cells, Genes].
        contains `.uns["neighbors"]` and `.uns["community_detection_rep"]`.
    """
    # confirm the representation is present
    if nn_representation not in adata.obsm.keys():
        msg = f"{nn_representation} is not a key in `.obsm`"
        raise ValueError(msg)

    adata.uns["community_detection_rep"] = nn_representation

    # the connectivity map is stored separately from the distance matrix
    # in `.uns["neighbors"]`, so `k` here isn't important
    n_neighbors = 15

    sc.pp.neighbors(
        adata=adata,
        n_neighbors=n_neighbors,
        use_rep=nn_representation,
    )
    return adata


def get_partition_fxn(
    method: str,
) -> Callable:
    """Return a partition function for the specified method.

    Parameters
    ----------
    method : str
        community detection method.

    Returns
    -------
    partition_fxn : Callable
        function for fitting a cluster partition.
        takes `adata`, `resolution: float`, and `key_added: str` as input.
        adds the new partition to `.obs[key_added]`.
    """
    if method.lower() not in COMMUNITY_DETECTION_METHODS:
        # this should never happen with `check_params`
        raise ValueError()
    return COMMUNITY_DETECTION_METHODS[method]


def fit_cluster_partitions(
    adata: anndata.AnnData,
    partition_fxn: Callable,
    max_resolution: float,
    n_resolutions: int,
) -> anndata.AnnData:
    """
    Fit a set of cluster partitions using a supplied community detection
    function across a range of specified resolution parameters.

    Parameters
    ----------
    adata : anndata.AnnData
        [Cells, Genes] object.
    partition_fxn : Callable
        function for fitting a cluster partition.
        takes `adata`, `resolution: float`, and `key_added: str` as input.
        adds the new partition to `.obs[key_added]`.
    max_resolution : float
        maximum resolution to test.
    n_resolutions : int
        number of resolution parameters to test.
        evenly spaced in (0, max_resolution].

    Returns
    -------
    adata : anndata.AnnData
        [Cells, Genes] with new partitions in `.obs`.
        partitions are stored as "partition_%02d"%(res*10).
    """
    res_to_test = np.linspace(0.0, max_resolution, n_resolutions)[1:]

    for res in res_to_test:
        partition_fxn(
            adata=adata, resolution=res, key_added="partition_%02d" % int(res * 10)
        )
    return adata


################################################
# partition evaluation
################################################


def get_validity_fxn(
    validity_metric: str,
) -> Callable:
    """Return a validity function for the specified metric.

    Parameters
    ----------
    validity_metric : str
        metric for cluster evaluation.

    Returns
    -------
    validity_fxn : Callable
        takes a [Cells, Genes] feature matrix `X: np.ndarray`
        and a vector of cluster labels `labels: Union[list, np.ndarray]`
        as input.
    """
    if validity_metric.lower() not in VALIDITY_METRICS:
        # this should never happen with `check_params`
        raise ValueError()
    return VALIDITY_METRICS[validity_metric]


def evaluate_cluster_partitions(
    adata: anndata.AnnData,
    validity_fxn: Callable,
) -> (pd.DataFrame, str):
    """
    Identify the cluster partition that maximizes a provided
    cluster validity metric.

    Parameters
    ----------
    adata : anndata.AnnData
        [Cells, Genes] object.
        cluster partitions in `.obs` as "partition_*".
        representation used for community detection must be
        stored as `.uns["community_detection_rep"]`.
    validity_fxn : Callable
        takes a [Cells, Genes] feature matrix `X: np.ndarray`
        and a vector of cluster labels `labels: Union[list, np.ndarray]`
        as input.

    Returns
    -------
    partition_scores : pd.DataFrame
        indexed by partition names with a "score" column.
        validity score for each partition in `.obs`.
    best_partition : str
        name of the best partition.
    """
    partition_prefix = "partition_"
    # identify all partitions for testing
    partitions = [
        x for x in adata.obs.columns if partition_prefix == x[: len(partition_prefix)]
    ]
    partitions = sorted(partitions)

    X = adata.obsm[adata.uns["community_detection_rep"]]

    partition_scores = pd.DataFrame(
        np.zeros(len(partitions)), columns=["score"], index=partitions
    )

    # get a validity score for each partition
    for p in partitions:
        labels = np.array(adata.obs[p])
        if len(np.unique(labels)) == 1:
            # assign a unimodal clustering assignment
            # the lowest score.
            score = -1.0
        else:
            score = validity_fxn(X=X, labels=labels)
        partition_scores.loc[p, "score"] = score

    # cast to array before `.argmax` since argmax of
    # `pd.Series` is currently in flux
    idx = np.argmax(np.array(partition_scores["score"]))
    best_partition = partition_scores.index[idx]

    return partition_scores, best_partition


################################################
# iterative clustering
################################################


def iterative_partition(
    adata: anndata.AnnData,
    max_iter: int = 3,
    **kwargs,
) -> anndata.AnnData:
    """Perform clustering in an iterative function.

    Parameters
    ----------
    adata : anndata.AnnData
        [Cells, Genes] object.
        if `.obs["partition_best"]` is present, it is used
        as the initialization for iterative clustering.
    max_iter : int
        maximum number of iterative clustering iterations.
    **kwargs : dict
        relevant kwargs are passed to `fit_cluster_partitions`
        and `evaluate_cluster_partitions`.

    Returns
    -------
    adata : anndata.AnnData
        `.obs["partition_best"]` is updated with the best iterative
        partition.
    """
    if "partition_best" not in adata.obs.columns:
        # initialize cells with low resolution community detection
        kwargs["partition_fxn"](
            adata,
            resolution=0.1,
            key_added="partition_best",
        )

    # create a vector of the new potential partition
    # we update this as we iterate across the clusters
    all_new_partition = np.array(adata.obs["partition_best"]).copy()

    # test each cluster to see if we can break it down further
    for c in adata.obs["partition_best"].unique():

        # create a cluster specific AnnData so we can use the same tools
        cluster = adata[adata.obs["partition_best"] == c, :].copy()

        # see if we can find new clusters within this cluster
        fit_cluster_partitions(
            adata=cluster,
            partition_fxn=kwargs["partition_fxn"],
            max_resolution=kwargs["max_resolution"],
            n_resolutions=kwargs["n_resolutions"],
        )

        # we've set up `evaluate_cluster_partitions` to return `-1.`
        # if a partition only has one constituent
        scores, best_partition = evaluate_cluster_partitions(
            adata=cluster,
            validity_fxn=kwargs["validity_fxn"],
        )

        # check if all the new paritions have no subclusters
        if np.all(scores["score"] == -1.0):
            # we're done! nothing new under the sun.
            continue
        else:
            # we need to test the new clusters to see if they improve the
            # overall partition
            pass

        cluster_new_partition = np.array(cluster.obs[best_partition])
        # append 'new_' to the values so we don't end up with namespace
        # collisions when we drop these back into `all_new_partition`
        cluster_new_partition = ["new_" + x for x in cluster_new_partition]

        # drop the new cluster partition into the partition of all the data
        # check if the silhouette improved
        all_test_partition = all_new_partition.copy()
        all_test_partition[adata.obs["partition_best"] == c] = cluster_new_partition

        adata.obs["partition_test"] = all_test_partition
        all_scores, all_best = evaluate_cluster_partitions(
            adata=adata, validity_fxn=kwargs["validity_fxn"]
        )

        if all_best == "partition_test":
            # the new partition improved the validity metric
            # we'll update the `all_new_partition` vector to include these new clusters
            all_new_partition[adata.obs["partition_best"] == c] = cluster_new_partition
        else:
            # the new clusters don't improve the validity metric
            # don't incorporate them into the updated vector
            pass

    # check if the new partition is the same as the old partition
    total_ari = adjusted_rand_score(all_new_partition, adata.obs["partition_best"])

    it = kwargs.get("_iter", 0)
    if total_ari == 1.0:
        # the partition didn't change after looping through all the clusters
        # we're done, return the `anndata.AnnData`
        return adata
    elif total_ari != 1.0 and it < max_iter:
        # the new parititon is different, update the anndata.AnnData
        # after resetting the namespace to str(integer) names
        all_new_partition = pd.Categorical(all_new_partition).codes.tolist()
        all_new_partition = list(map(str, all_new_partition))
        adata.obs["partition_best"] = all_new_partition

        # recurse `iterative_partition` to try and subcluster things further
        print("Entering iteration %d" % it)
        kwargs["_iter"] = it + 1
        return iterative_partition(adata, **kwargs)


################################################
# visualization
################################################


def plot_validity_scores(
    partition_scores: pd.DataFrame,
    out_path: str,
) -> None:
    """Plot partition scores as a function of resolution"""
    partitions = partition_scores.index.tolist()
    partitions = [x for x in partitions if x.split("_")[1].isnumeric()]
    resolutions = [float(x.split("_")[1]) / 10.0 for x in partitions]

    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    ax.plot(
        resolutions,
        partition_scores.loc[partitions, "score"],
    )
    ax.set_xlabel("Resolution", fontsize=14)
    ax.set_ylabel("Score", fontsize=14)
    ax.set_title("Partition Validity Scores", fontsize=14)
    plt.tight_layout()
    plt.savefig(
        osp.join(out_path, "line_partition_validity_scores.pdf"),
    )
    return


def plot_partitions(
    adata: anndata.AnnData,
    latent: str,
    out_path: str,
) -> None:
    """Plot each cluster partition in a specified latent space.

    Parameters
    ----------
    adata : anndata.AnnData
        [Cells, Genes]. must have "partition_*" in `.obs` and
        `X_{latent}` in `.obsm` for plotting.
    latent : str
        name of the latent representation to use for plotting.
        {"pca", "tsne", "umap"}.
    out_path : str
        path for plot outputs.

    Returns
    -------
    None.
    """
    # identify all partitions for testing
    partition_prefix = "partition_"
    partitions = [
        x
        for x in adata.obs.columns
        if partition_prefix == x[: len(partition_prefix)]
        and x[len(partition_prefix) :].isnumeric()
    ]
    partitions = sorted(partitions)

    plot_fxn = LATENTS[latent]

    # set scanpy plotting settings
    sc.set_figure_params(dpi_save=300)
    sc.settings.figdir = out_path

    # plot latent spaces with partitions as color schemes
    for p in partitions:
        plot_fxn(
            adata=adata,
            color=p,
            palette="tab20",
            save=f"_{p}.pdf",
            legend_loc="on data",
            legend_fontsize=9,
        )
    return


################################################
# main
################################################


def make_parser():
    parser = configargparse.ArgParser(
        description="Perform heuristic cell and gene filtering."
    )
    parser.add_argument(
        "--config",
        is_config_file=True,
        required=False,
        help="path to a configuration file.",
    )
    parser.add_argument(
        "--data", type=str, required=True, help="path to an AnnData `.h5ad` object."
    )
    parser.add_argument(
        "--out_path",
        type=str,
        required=True,
        help="output path for a copy of the filtered AnnData object.\
                       if `None`, performs the operation in-place.",
    )
    parser.add_argument("--inplace", action="store_true", help="modify input in-place.")
    parser.add_argument(
        "--method",
        type=str,
        default="louvain",
        help='community detection method to use for clustering. {"louvain", "leiden"}',
    )
    parser.add_argument(
        "--max_resolution", type=float, default=1.0, help="maximum resolution to test."
    )
    parser.add_argument(
        "--n_resolutions",
        type=int,
        default=11,
        help="number of resolution parameters to test. evenly spaced in (0, max_resolution].",
    )
    parser.add_argument(
        "--validity_metric",
        type=str,
        default="silhouette",
        help="cluster validity metric to use for partition selection.",
    )
    parser.add_argument(
        "--nn_representation",
        type=str,
        default="X_pca",
        help="representation in `.obsm` to use for building a nearest neighbor graph.",
    )
    parser.add_argument(
        "--plot_latent",
        type=str,
        default="umap",
        help="representation in `.obsm` to use for plotting cluster partitions.",
    )
    parser.add_argument(
        "--max_iter",
        type=int,
        default=1,
        help="maximum number of clustering iterations to perform.",
    )
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()

    # check to ensure parameters are valid
    check_params(args)
    os.makedirs(args.out_path, exist_ok=True)

    adata = load_data(data=args.data)
    print("%d cells and %d genes are present in the input object." % adata.shape)

    print("Building a nearest neighbor graph...")
    build_nn_graph(
        adata=adata,
        nn_representation=args.nn_representation,
    )

    print("Fitting cluster partitions...")
    partition_fxn = get_partition_fxn(
        method=args.method,
    )

    validity_fxn = get_validity_fxn(
        validity_metric=args.validity_metric,
    )

    if args.max_iter == 1:
        fit_cluster_partitions(
            adata=adata,
            partition_fxn=partition_fxn,
            max_resolution=args.max_resolution,
            n_resolutions=args.n_resolutions,
        )
    else:
        iterative_partition(
            adata=adata,
            max_iter=args.max_iter,
            partition_fxn=partition_fxn,
            max_resolution=args.max_resolution,
            n_resolutions=args.n_resolutions,
            validity_fxn=validity_fxn,
        )

    print("Evaluating cluster partitions...")
    partition_scores, best_partition = evaluate_cluster_partitions(
        adata=adata,
        validity_fxn=validity_fxn,
    )

    # save scores
    partition_scores.to_csv(
        osp.join(args.out_path, "partition_validity_scores.csv"),
    )

    # set best partition
    # TODO: Add the ability for users to choose a best partition qualitatively
    adata.obs["partition_best"] = adata.obs[best_partition]

    print("Generating plots...")
    plot_path = osp.join(args.out_path, "plots")
    os.makedirs(plot_path, exist_ok=True)

    plot_partitions(
        adata=adata,
        latent=args.plot_latent,
        out_path=plot_path,
    )

    plot_validity_scores(
        partition_scores=partition_scores,
        out_path=plot_path,
    )

    print("Saving AnnData...")
    adata.write_h5ad(
        osp.join(args.out_path, osp.basename(args.data)),
    )

    if args.inplace:
        # modify inplace
        print("Modifying input in-place...")
        adata.write_h5ad(args.data)

    return


if __name__ == "__main__":
    main()
