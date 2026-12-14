"""Perform CPM normalization and log plus 1 transformation on the counts
from an input AnnData object.
"""
import anndata
import scanpy as sc
import numpy as np
import os
import os.path as osp
import configargparse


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


def make_parser():
    parser = configargparse.ArgParser(
        description="Perform CPM normalization and log1p transformation."
    )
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
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()

    adata = load_data(data=args.data)
    print("%d cells and %d genes are present in the input object." % adata.shape)

    # adata.raw = adata

    # raw is now the raw, unnormalized counts
    # .X is now log1p(CPM)
    sc.pp.normalize_per_cell(adata, counts_per_cell_after=1e6)
    sc.pp.log1p(adata)

    if args.out_path is not None:
        if not osp.exists(args.out_path):
            os.mkdir(args.out_path)

        save_path = osp.join(args.out_path, osp.basename(args.data))
        print("Saving the filtered object to %s" % save_path)
        adata.write_h5ad(save_path)
    else:
        print("Performing filtering in place...")
        adata.write_h5ad(args.data)
    return


if __name__ == "__main__":
    main()
