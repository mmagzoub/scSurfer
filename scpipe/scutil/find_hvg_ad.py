"""Identify highly variable features in an AnnData experiment"""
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
    parser = configargparse.ArgParser(description="Find highly variable genes.")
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
        "--n_top_genes",
        type=int,
        default=2000,
        help="number of the most variable genes to identify.",
    )
    parser.add_argument(
        "--flavor",
        type=str,
        default='seurat_v3',
        help="Choose the flavor for identifying highly variable genes from ‘seurat’, ‘cell_ranger’, ‘seurat_v3’"
    )
    parser.add_argument(
        "--layer",
        type=str,
        default=None,
        help="If provided, use adata.layers[layer] for expression values instead of adata.X.",
    )
    parser.add_argument(
        "--batch_key",
        type=str,
        default=None,
        help="If specified, highly-variable genes are selected within each batch separately and merged.",
    )
    parser.add_argument(
        "--min_disp",
        type=float,
        default=None,
        help="minimum normalized dispersion to consider a gene highly variable.",
    )
    parser.add_argument(
        "--min_mean",
        type=float,
        default=None,
        help="minimum mean expression to consider a gene highly variable.",
    )
    parser.add_argument(
        "--max_mean",
        type=float,
        default=None,
        help="maximum mean expression to consider a gene highly variable.",
    )
    raw_var_help = (
        "use raw variance estimates rather than normalized dispersion values.\n"
    )
    raw_var_help += "useful for normalization with `0` centering."
    parser.add_argument("--use_raw_variance", action="store_true", help=raw_var_help)
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()

    # convert str arguments of 'None' to the keyword `None`
    if args.out_path == "None":
        args.out_path = None

    # load data
    adata = load_data(data=args.data)
    if adata.uns and 'log1p' in adata.uns.keys():
        adata.uns['log1p']["base"] = None
    print("%d cells and %d genes are present in the input object." % adata.shape)

    # compute dispersions to identify highly variable genes
    sc.pp.highly_variable_genes(
        adata=adata,
        flavor = args.flavor,
        n_top_genes=args.n_top_genes,
        batch_key = 'alignment_sample_origin',
        min_disp=args.min_disp,
        min_mean=args.min_mean,
        max_mean=args.max_mean
    )

    if args.use_raw_variance:
        # reset `.var['highly_variable_genes']` based on raw variance estimates
        if type(adata.X) is not np.ndarray:
            variances = np.std(adata.X.toarray(), axis=0) ** 2
        else:
            variances = np.std(adata.X, axis=0) ** 2
        rank_idx = np.argsort(variances)  # low to high
        top_indices = rank_idx[-args.n_top_genes :].astype(np.int32)
        hvg_bidx = np.zeros(adata.shape[1], dtype=np.bool)
        hvg_bidx[top_indices] = True

        adata.var["highly_variable"] = hvg_bidx

    # HVG indicator is stored as an `np.bool` in `.var['highly_variable']`.
    n_hvg = np.sum(adata.var["highly_variable"])
    print(f"{n_hvg} highly variable genes selected.")

    # generate plots of the selected highly variable genes
    plot_path = osp.join(
        args.out_path,
        "plots/",
    )
    os.makedirs(plot_path, exist_ok=True)
    sc.settings.figdir = plot_path
    sc.set_figure_params(dpi_save=300)

    plot_axis = ['means', 'variances', 'variances_norm', 'dispersions', 'dispersions_norm']
    log1p = lambda x : np.log(adata.var[x] + 1)
    for x in plot_axis:
        if x in adata.var.columns:
            adata.var[x] = log1p(x)
    
    sc.pl.highly_variable_genes(
        adata,
        save="_hvg.png",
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
