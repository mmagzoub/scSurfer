"""Generate a UMAP embedding from an AnnData experiment"""
import anndata
import scanpy as sc
import numpy as np
import os
import os.path as osp
import configargparse

#################################
# data loading
#################################


def load_data(*, data: str) -> anndata.AnnData:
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
        raise ValueError("data %s is not an `.h5ad` file." % osp.basename(args.data))
    adata = anndata.read_h5ad(data)

    return adata


#################################
# main
#################################


def make_parser():
    parser = configargparse.ArgParser(description="Perform PCA.")
    parser.add_argument(
        "--config",
        is_config_file=True,
        required=False,
        help="path to a configuration file.",
    )
    parser.add_argument("--data", type=str, help="path to an AnnData `.h5ad` object.")
    parser.add_argument(
        "--out_path",
        type=str,
        default=None,
        help="output path for a copy of the filtered AnnData object.\
                       if `None`, performs the operation in-place.",
    )
    parser.add_argument(
        "--representation",
        type=str,
        default="X_pca",
        help="representation to use for nearest neighbor graph construction.",
    )
    parser.add_argument(
        "--n_neighbors",
        type=int,
        default=15,
        help="number of neighbors in the binarized nearest neighbor graph.",
    )
    min_dist_help = "min dist allowed between points in the embedding.\n"
    min_dist_help += "lower values give more tightly packed embeddings."
    parser.add_argument("--min_dist", type=float, default=0.5, help=min_dist_help)

    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    # load data
    adata = load_data(data=args.data)
    print("%d cells and %d genes are present in the input object." % adata.shape)

    # ensure the desired representation is in `adata`
    if args.representation not in adata.obsm.keys() and args.representation != "X":
        msg = f"{args.representation} is not in `adata.obsm`."
        msg += "must be in `.obsm` or `==X`."
        raise ValueError(msg)

    # build nearest neighbor graph
    sc.pp.neighbors(
        adata,
        n_neighbors=args.n_neighbors,
        use_rep=args.representation,
    )

    # UMAP embedding
    # stores embedding in `.obsm['X_umap']`
    # TODO: consider adding additional parameters for UMAP
    sc.tl.umap(
        adata,
        min_dist=args.min_dist,
    )

    # plot
    plot_path = osp.join(
        args.out_path,
        "plots",
    )
    os.makedirs(plot_path, exist_ok=True)

    sc.settings.figdir = plot_path
    sc.set_figure_params(dpi_save=300)
    # n.b. assumes `n_counts` is present
    sc.pl.umap(
        adata,
        color="n_counts",
        save="_n_counts.png",
    )

    if args.out_path is not None:
        os.makedirs(args.out_path, exist_ok=True)

        save_path = osp.join(args.out_path, osp.basename(args.data))
        print("Saving the filtered object to %s" % save_path)
        adata.write_h5ad(save_path)
    else:
        print("Performing filtering in place...")
        adata.write_h5ad(args.data)

    return


#################################
# __main__
#################################


if __name__ == "__main__":
    main()
