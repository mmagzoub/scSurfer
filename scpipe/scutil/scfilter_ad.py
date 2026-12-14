"""Perform heuristic cell and gene filtering on an AnnData object"""
import anndata
import scanpy as sc
import numpy as np
import os
import os.path as osp
import configargparse
from collections import defaultdict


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
        description="Perform heuristic cell and gene filtering."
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
    parser.add_argument(
        "--include",
        type=str,
        default=None,
        help="retain samples with given  attributes, specified using the following format <column name>:value1,value2;<column name>:value;<bool column>"
    )
    parser.add_argument(
        "--exclude",
        type=str,
        default=None,
        help="filter samples with given attributes,  specified using the following format <column1>:valueA,valueB;<column2>:valueC;<bool column>"
    )   
    parser.add_argument(
        "--otsu_threshold",
        type = bool,
        default=False,
        help="filter out droplets with less reads than sample depth threshold set using otsu."
    )
    parser.add_argument(
        "--min_counts",
        type=int,
        default=100,
        help="minimum number of transcript counts for retained cell barcodes.",
    )
    parser.add_argument(
        "--max_counts",
        type=int,
        default=None,
        help="maximum number of transcript counts for retained cell barcodes.",
    )
    parser.add_argument(
        "--min_cells",
        type=int,
        default=10,
        help="remove genes expressed in fewer than `min_cells`.",
    )
    parser.add_argument(
        "--min_genes",
        type=int,
        default=10,
        help="remove cells with fewer than `min_genes`.",
    )
    parser.add_argument(
        "--max_perc_mito",
        type=float,
        default=None,
        help="maximum percentage of transcripts mapping to the \
                       mitochondrial genome in retained cell barcodes.",
    )
    parser.add_argument(
        "--max_perc_ambient",
        type=float,
        default=None,
        help="maximum percentage of transcripts belonging to the ambient \
                    rna profile estimated by Cellbender in retained cell barcodes.",
    )
    parser.add_argument(
        "--max_perc_rrna",
        type=float,
        default=None,
        help="maximum percentage of transcripts mapping to the rRNAs \
                       in retained cell barcodes.",
    )
    parser.add_argument(
        "--gene_biotype",
        type=str,
        default=None,
        help='filter to genes with a specified "gene_biotype" attribute.',
    )
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()

    adata = load_data(data=args.data)
    print("%d cells and %d genes are present in the input object." % adata.shape)
    
    def get_attributes(atts):
        parse_attribute_values =  [x.split(":") for x in atts.split(";")]
        attributes = [x[0] for x in parse_attribute_values]
        
        attribute_values = defaultdict(list)
        for att_values in parse_attribute_values:
            att = att_values[0]
            if len(att_values) > 1:
                values = att_values[1]
                attribute_values[att] = values.split(",")

        return attributes, attribute_values
    if args.include:
        atts, att_values = get_attributes(args.include)
        for att in atts:
            values = att_values[att]
            print(att, values)
            if len(values) > 0:
                adata = adata[np.in1d(adata.obs[att], list(values))]
            else:
                # boolean attribute
                adata = adata[adata.obs[att]]
        print(
        "%d cells and %d genes are present after retaining samples by attribute(s)." % adata.shape
        )   
    if args.exclude:
        atts, att_values = get_attributes(args.exclude)
        for att in atts:
            values = att_values[att]
            print(att, values)
            if len(values) > 0:
                adata = adata[~np.in1d(adata.obs[att], values)]
            else:
                # boolean attribute
                adata = adata[~adata.obs[att]]
        print(
        "%d cells and %d genes are present after filtering samples by attribute(s)." % adata.shape
        )

    if args.otsu_threshold:
        adata = adata[adata.obs['cell_containing_barcode']]
        print(
            "%d cells and %d genes are present after `otsu` filtering."
            % adata.shape
        )
        
    if args.min_counts is not None:
        sc.pp.filter_cells(adata, min_counts=args.min_counts)
        print(
            "%d cells and %d genes are present after `min_counts` filtering."
            % adata.shape
        )
    if args.max_counts is not None:
        sc.pp.filter_cells(adata, max_counts=args.max_counts)
        print(
            "%d cells and %d genes are present after `max_counts` filtering."
            % adata.shape
        )
        
    if args.min_genes is not None:
        keep_bidx = adata.obs["n_genes"] >= args.min_genes
        adata = adata[keep_bidx, :].copy()
        print(
            "%d cells and %d genes are present after `min_genes` filtering."
            % adata.shape
        )

    if args.max_perc_mito is not None:
        if "perc_mito" not in adata.obs.columns:
            raise ValueError(
                '"perc_mito" must be a column in `.obs` to use `max_perc_mito`.'
            )

        keep_bidx = adata.obs["perc_mito"] <= args.max_perc_mito
        adata = adata[keep_bidx, :].copy()
        print(
            "%d cells and %d genes are present after `max_perc_mito` filtering."
            % adata.shape
        )
        
    if args.max_perc_ambient is not None:
        if "perc_ambient" not in adata.obs.columns:
            raise ValueError(
                '"perc_ambient" must be a column in `.obs` to use `max_perc_ambient`.'
            )

        keep_bidx = adata.obs["perc_ambient"] <= args.max_perc_ambient
        adata = adata[keep_bidx, :].copy()
        print(
            "%d cells and %d genes are present after `max_perc_ambient` filtering."
            % adata.shape
        )

    if args.max_perc_rrna is not None:
        if "perc_rrna" not in adata.obs.columns:
            raise ValueError(
                '"perc_rrna" must be a column in `.obs` to use `max_perc_rrna`.'
            )

        keep_bidx = adata.obs["perc_rrna"] <= args.max_perc_rrna
        adata = adata[keep_bidx, :].copy()
        print(
            "%d cells and %d genes are present after `max_perc_rrna` filtering."
            % adata.shape
        )

    if args.min_cells is not None:
        sc.pp.filter_genes(adata, min_cells=args.min_cells)
        print(
            "%d cells and %d genes are present after `min_cells` filtering."
            % adata.shape
        )
        
    if args.gene_biotype is not None:
        if "gene_biotype" not in adata.var.columns:
            msg = '"gene_biotype" is not described in `.var`.'
            raise ValueError(msg)

        bidx = adata.var["gene_biotype"] == args.gene_biotype
        if np.sum(bidx) == 0:
            msg = '0 genes met the "gene_biotype" specification.'
            raise ValueError(msg)
        adata = adata[:, bidx].copy()

    print("%d cells and %d genes are present in the object for saving." % adata.shape)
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
