"""Perform PCA on an AnnData experiment"""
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
        "--use_highly_variable_genes",
        action="store_true",
        help='use only the highly variable genes in `.var["highly_variable"]`.',
    )
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()

    # load data
    adata = load_data(data=args.data)
    print("%d cells and %d genes are present in the input object." % adata.shape)

    # centers/scales, run pca
    # stores output in `.obsm['X_pca']`, `.varm['PCs']`, `.uns['pca']`
    sc.tl.pca(
        adata,
        use_highly_variable=args.use_highly_variable_genes,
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
    sc.pl.pca(
        adata,
        color="n_counts",
        save="_n_counts.png",
    )

    # write output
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
