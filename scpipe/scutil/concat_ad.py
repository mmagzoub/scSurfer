"""Align a set of FASTQs and generate a counts matrix h5ad using
kallisto | bustools
"""
import os
import os.path as osp
import configargparse
import numpy as np
import pandas as pd
import glob
from datetime import datetime
import slurm
import subprocess
import scanpy as sc
import anndata

# for barcode thresholding
from skimage.filters import threshold_otsu

# for knee plot
import matplotlib.pyplot as plt
import matplotlib  # for types
import seaborn as sns

import typing
from collections import defaultdict as dd, Counter

import pickle

# kallisto bustools references
REFERENCES = {
    "mouse": "/scratch3/mo/singlecell/references/mouse/star_solo/genes.gtf",
    "mouse_rrna": "/scratch3/mo/singlecell/references/mouse/star_mm10_rRNA/genes.gtf",
    "yeast" : "/home/mo/shared_repos/yeast_seqNN/R64_annotations/S288C_R64-3-1.gtf"
}

RESERVED = [
    "model", "plots", "seurat", "qc_plots", "__pycache__"
]

def make_parser():
    parser = configargparse.ArgParser(
        description="Join data for each sample and format output anndata.",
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
        "--join",
        type=str,
        help="join method to use: {outer, inner}",
        default="outer",
    )
    parser.add_argument(
        "--sample_annot",
        type=str,
        required=False,
        default=None,
        help="path to a sheet with additional annotations. Sheet must contain a Sample_Name column that matches the ids in the sample_sheet.",
    )
    parser.add_argument(
        "--reference",
        type=str,
        required=True,
        help="path to transcriptome reference gtf or species name: {human, mouse}.",
    )

    return parser


##########################################
# gene attributes
##########################################


def gtf_attr2dict(attribute: str) -> dict:
    """Parse the GTF attribute tag into a dictionary.

    Parameters
    ----------
    attribute : str
        GTF attribute string. key value pairs separated by "; ", with keys and
        values separated by " ".

    Returns
    -------
    gtf_dict : dict
        keyed by keys in the GTF attribute tag.
        e.g. "gene_id", "gene_version"...
    """
    gtf_dict = {
        x.split(" ")[0]: x.split(" ")[1].strip('"').strip('";')
        for x in attribute.split("; ")
    }
    return gtf_dict


def count_splice_sites(
    gtf_file: typing.io.TextIO,
) -> pd.DataFrame:
    """Count unique splice sites within each gene.

    Parameters
    ----------
    gtf_file : typing.io.TextIO

    Returns
    -------
    trans_df : pd.DataFrame
        columns [gene_id, n_splice_sites, length]
        describes the number of splice sites and length for each gene_id.

    Notes
    -----
    Logic and parsing code borrowed from from HISAT2
    `hisat2_extract_splice_sites.py`.
    https://ccb.jhu.edu/software/hisat2/index.shtml

    We compute length as the maximum distance between start and end locations
    for any annotated element of the gene_id.
    """
    genes = dd(list)
    trans = {}

    # Parse valid exon lines from the GTF file into a dict by transcript_id
    for line in gtf_file:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "#" in line:
            line = line.split("#")[0].strip()

        try:
            (
                chrom,
                source,
                feature,
                left,
                right,
                score,
                strand,
                frame,
                values,
            ) = line.split("\t")
        except ValueError:
            continue
        left, right = int(left), int(right)

        if feature != "exon" or left >= right:
            continue

        values_dict = {}
        for attr in values.split(";")[:-1]:
            attr, _, val = attr.strip().partition(" ")
            values_dict[attr] = val.strip('"')

        if "gene_id" not in values_dict or "transcript_id" not in values_dict:
            continue
        # here we group total exons by gene_id rather than
        # transcript_id used by hisat2
        gene_id = values_dict["gene_id"]
        if gene_id not in trans:
            trans[gene_id] = [chrom, strand, [[left, right]]]
            genes[values_dict["gene_id"]].append(values_dict["transcript_id"])
        else:
            trans[gene_id][2].append([left, right])

    # Sort exons and merge where separating introns are <=5 bps
    for tran, [chrom, strand, exons] in trans.items():
        exons.sort()
        tmp_exons = [exons[0]]
        for i in range(1, len(exons)):
            if exons[i][0] - tmp_exons[-1][1] <= 5:
                tmp_exons[-1][1] = exons[i][1]
            else:
                tmp_exons.append(exons[i])
        trans[tran] = [chrom, strand, tmp_exons]

    starts = [np.array(x[2])[:, 0].min() for x in trans.values()]
    ends = [np.array(x[2])[:, 1].max() for x in trans.values()]

    trans_df = pd.DataFrame(
        {
            "gene_id": [k for k in trans.keys()],
            "n_splice_sites": [len(x[2]) - 1 for x in trans.values()],
            "length": np.array(ends) - np.array(starts),
        },
    )
    return trans_df


def add_gtf_attributes(
    adata: anndata.AnnData,
    reference: str,
) -> anndata.AnnData:
    """Parses the cellranger reference GTF to add gene attributes.

    Parameters
    ----------
    adata : anndata.AnnData
        [Cells, Genes].
    reference : str
        path to a GTF formatted reference.

    Returns
    -------
    adata : anndata.AnnData
        [Cells, Genes] with added attributes to `.var`.
            'contig' -- e.g. 1, MT.
            'gene_id' -- e.g. Ensembl gene IDs.
            'gene_biotype' -- e.g. "protein_coding", "lincRNA".
            'mitochondrial' -- bool, Mt-genome gene.
    """
    # load the gtf
    gtf = pd.read_csv(
        reference,
        delimiter="\t",
        comment="#",
        dtype=str,
    )
    gtf.columns = [
        "contig",
        "source",
        "feature",
        "start",
        "end",
        "score",
        "strand",
        "frame",
        "attribute",
    ]

    # parse gtf attributes
    attr_list = gtf["attribute"].tolist()
    attributes = []
    for i in range(len(attr_list)):
        attributes.append(
            gtf_attr2dict(attr_list[i]),
        )

    # add attribute key:val pairs to the main df
    # if any(["biotype" in attr for attr in attributes]):
    #     transcript_type = "transcript_biotype"
    #     gene_type = "gene_biotype"
    # elif any(["type" in attr for attr in attributes]):
    #     transcript_type = "transcript_type"
    #     gene_type = "gene_type"
    # else:
    #     transcript_type = None
    #     gene_type = None
        
    attr_keys = [
        "gene_id",
        "gene_name",
        "gene_type",
        "transcript_type",
        "transcript_support_level",
    ]
  
    for k in attr_keys:
        gtf[k] = [x.get(k, "None") for x in attributes]

    # count splice sites in each transcript
    with open(reference, "r") as gtf_file:
        splice_df = count_splice_sites(
            gtf_file=gtf_file,
        )

    gtf = gtf.merge(splice_df, on="gene_id", how="left")

    # code unannotated transcript support as the "highest" score
    # support scores are ranked best to worst, 1 - 5
    gtf["transcript_support_level"] = gtf["transcript_support_level"].map(
        lambda x: int(x) if x.isdigit() else 6
    )

    # identify pseudogenes
    # if transcript_type is not None:
    gtf["pseudogene_status"] = gtf["transcript_type"].map(
        lambda x: True if "pseudogene" in x else False
    )

    # transfer transcript_support_status information to the gtf
    support = gtf.loc[:, ["gene_id", "transcript_support_level"]]
    support = support.groupby("gene_id").min()
    support = support.reset_index()
    gtf = gtf.merge(support, how="left", on="gene_id")

    # transfer pseudogene status to the gtf
    pseudo = gtf.loc[:, ["gene_id", "pseudogene_status"]]
    pseudo = pseudo.groupby("gene_id").sum()
    pseudo["pseudogene_status"] = pseudo["pseudogene_status"].map(
        lambda x: True if x > 0 else False
    )
    pseudo = pseudo.reset_index()
    gtf = gtf.merge(pseudo, how="left", on="gene_id")

    # rename columns and drop duplicates from merges
    gtf = gtf.rename(
        columns={
            "pseudogene_status_y": "pseudogene_status",
            "transcript_support_level_y": "transcript_support_level",
        },
    )
    gtf = gtf.drop("pseudogene_status_x", axis = 1)
    gtf = gtf.drop("transcript_support_level_x", axis = 1)

    if "gene_id" not in adata.var.columns and "gene_ids" in adata.var.columns:
        adata.var = adata.var.rename(columns = {"gene_ids":"gene_id"})
            
    # drop duplicate annotations for each gene id
    gtf = gtf.drop_duplicates("gene_id")
    gtf.index = gtf.gene_id
    print("gtf")
    print(gtf.head())
    # print(gtf.loc[:, ["gene_id", "gene_name", "gene_type"]].head())
    # add attributes to the anndata `.var` annotation by joining
    # on gene_ids
    # var = adata.var.copy()

    # moved to add_gene_annotations
    # cellranger uses "gene_ids" to label gene_id
    # match the column names if this is the case


    print("var")
    print(var.head())

    # var["order"] = np.arange(var.shape[0])
    # var_cat = pd.merge(
    #     var,
    #     gtf,
    #     on="gene_id",
    #     how="left",
    # )
    # # ensure order is preserved
    # var_cat = var_cat.sort_values("order")

    # # typecast contig names to str in case some are int
    # # var_cat["contig"] = var_cat["contig"].map(str).tolist()
    # print("var cat")
    # print(var_cat.head())

    # copy over useful attributes
    attrs_to_copy = [
        "contig",
        "gene_type",
        "n_splice_sites",
        "length",
        "pseudogene_status",
        "transcript_support_level",
    ]
    if "gene_name" not in adata.var.columns:
        attrs_to_copy += ["gene_name"]
    for k in attrs_to_copy:
        # adata.var[k] = var_cat[k].tolist()
        adata.var[k] = gtf.loc[adata.var_names][k]
    print("adata.var")
    print(adata.var.head())

    # is the gene mitochondrial?
    adata.var["mitochondrial"] = np.logical_or.reduce(
        [
            adata.var["contig"] == "MT",
            adata.var["contig"] == "chrM",
            adata.var["contig"] == "MtDNA",
            adata.var["contig"] == "chrmt"
        ]
    )

    return adata

def add_gene_annotations(args, adata):
    # get gene names from `t2g.txt`
    if args.reference.lower() in REFERENCES.keys():
        reference = REFERENCES[args.reference]
    else:
        # the reference dir must contain `index.idx` and `t2g.txt`
        reference = args.reference
    
    print(adata.var.columns)
    
    if "gene_id" not in adata.var.columns and "gene_ids" in adata.var.columns:
        adata.var = adata.var.rename(columns = {"gene_ids":"gene_id"})
    
    # gene_ids.index
    
    # for STARsolo output h5ad vars will be indexed using
    # gene names, which are overloaded where multiple gene ids can
    # map to a single gene name in rare cases. Duplicate gene names
    # in the index are made unique by appending -1.
    # lets update to the proper gene names using the gene_id to transcript_id mappings
    # adata.var["gene_name"] = t2g.loc[adata.var.gene_id, "gene_name"].tolist()
    # adata.var["gene_name"] = adata.var.index.apply(
    #     lambda x: x.split("-")[0]
    # )                     
    # adata.var["gene_id_orig"] = t2g.loc[adata.var.gene_id, "gene_id_orig"].tolist()
    
    adata.var["gene_id_orig"] = adata.var['gene_id'].tolist()
    adata.var["gene_id"] = adata.var["gene_id_orig"].apply(
        lambda x: x.split(".")[0]
    )
    
    # remove genes_ids with overloaded, and gene_ids missing gene_names
    # adata = adata[:, ~pd.isna(adata.var["gene_name"])]
    overloaded_gene_ids = adata.var.duplicated(subset = "gene_id", keep = False)
    adata = adata[:, ~overloaded_gene_ids]
        
    # add gtf properties
    print("Adding gene properties from the GTF...")
    # gtf_path = osp.join(reference, "genes.gtf")
    if osp.exists(gtf_path):
        # use GTF for gene annotations
        adata = add_gtf_attributes(
            adata = adata,
            reference = gtf_path,
        )
    adata.var.index = adata.var["gene_name"]
    adata.var.index.name = None
    adata.var_names_make_unique()

    return adata



##########################################
# main()
##########################################

def main():
    parser = make_parser()
    args = parser.parse_args()

    print("\nBuilding datasets.\n")
    
    align_path = osp.join(
        osp.split(args.path_to_h5ad)[0],
        "alignments"
    )
    align_dirs = sorted(glob.glob(osp.join(align_path, "*")))
    align_dirs = list(
        filter(osp.isdir, align_dirs),
    )
    align_dirs = [
        x for x in align_dirs 
        # folowing names are reserved
        # otherwise all dirs correspond to input samples
        if all([reserved not in x for reserved in RESERVED])
    ]
    align_samples = [osp.split(d)[-1] for d in align_dirs]
    
    print(f"Found {len(align_samples)} aligned samples.")
    print()
    for d in align_samples:
        print("\t" + d)
    print()

    anndata_inputs = {}
    raw_inputs = {
        # x: osp.join(align_path, x, "counts_unfiltered", "adata.h5ad")
        x: osp.join(align_path, x, "counts", "adata.h5ad")
        for x in align_samples
    }
    anndata_inputs['raw'] = raw_inputs
        
#     solo_exists = [
#         osp.isdir(osp.join(align_path, x, "counts_solo")) for x in align_samples
#     ]
#     if all(solo_exists):
#         solo_inputs = {
#             x: osp.join(align_path, x, "counts_solo", "adata.h5ad")
#             for x in align_samples
#         }
#         anndata_inputs['solo'] = solo_inputs
    
#     cellbender_exists = [
#             osp.isdir(osp.join(align_path, x, "counts_cellbender")) for x in align_samples
#     ]
#     if all(cellbender_exists):
#         cb_inputs = {
#             x: osp.join(align_path, x, "counts_cellbender", "adata.h5ad")
#             for x in align_samples
#         }
#         anndata_inputs['cellbender'] = cb_inputs
    
    # merge and format anndata objects
    print(f"Loading {len(align_samples)} h5ads...")
    input_ads = []
    for x in align_samples:
        print(f"Loading {x}")
        path_raw = anndata_inputs['raw'][x]
        ad = anndata.read_h5ad(path_raw)
        ad.obs_names_make_unique()
        ad.layers['raw'] = ad.X
        
        # call cell barcodes from barcodes not associated with cells 
        # using cellRanger default method for empty droplets.
        n_counts = np.array(ad.layers['raw'].sum(1)).flatten()
        m = threshold_otsu(n_counts)
        threshold = m / 10
        cell_containing_bidx = n_counts > threshold
        ad.obs["cell_barcode_otsu"] = cell_containing_bidx
        ad.obs["cell_barcode"] = ad.obs["cell_barcode_otsu"]
 
#          if all(cellbender_exists):
#             path_cb = anndata_inputs['cellbender'][x]
#             ad_cb = anndata.read_h5ad(path_cb) 
#             ad_cb.obs_names_make_unique()
#             ad.X = ad_cb[ad.obs.index, ad.var.index].X
#             ad.obs['cell_barcode_cellbender'] = ad_cb[ad.obs.index].obs.cell_containing_barcode
#             ad.obs["cell_barcode"] = ad.obs['cell_barcode_cellbender']

#         if all(solo_exists):
#             path_solo = anndata_inputs['solo'][x]
#             solo_ad = anndata.read_h5ad(path_solo)
#             solo_ad.obs_names_make_unique()
#             solo_predictions = solo_ad.obs["is_doublet"]
#             ad.obs["doublet_barcode_solo"] = False
#             ad.obs.loc[solo_predictions.index, "doublet_barcode_solo"] = solo_predictions
#             ad.obs["doublet_barcode"] = ad.obs['doublet_barcode_solo']
            
        ad.layers['counts'] = ad.X
        ad.obs["alignment_sample_origin"] = x
        ad.obs["n_counts"] = n_counts
        
        input_ads.append(ad)

    if len(input_ads) == 1:
        print("Only one h5ad found...")
        adata = input_ads[0]
    else:
        print("Concatenating...")
        # most `.var` and `.uns` attributes should be identical across AnnData objects
        # in a single study, so we use .concat with merge='first' to only
        # include first occurance of each `.var` in new joined object.
        adata = anndata.concat(input_ads, join=args.join, merge="first")

    adata.var["n_cells"] = np.array(np.sum(adata.X > 0, 0)).flatten()
    adata.obs["barcode"] = adata.obs.index
    
    sample_index = list(set(adata.obs['alignment_sample_origin']))
    map_index = {s:str(i) for i,s in zip(range(1, len(sample_index) + 1), sample_index)}
    adata.obs["Sample_Idx"] = [map_index[s] for s in adata.obs["alignment_sample_origin"]]
    adata.obs.index = adata.obs['barcode'] + "-" + adata.obs["Sample_Idx"]
    adata.obs = adata.obs.drop(labels = "Sample_Idx", axis = 1)
               
    # remove non-informative droplets and genes
    sc.pp.filter_genes(adata, min_cells=1)
    adata = adata[adata.obs["n_counts"] > 0]
    
    # add sample annotations if provided
    
    if args.sample_annot:
        print("Adding sample annotations")
        sample_annotations = pd.read_csv(args.sample_annot)
        # remove date prefix
        # adata.obs["Sample_Name"] = adata.obs.alignment_sample_origin.apply(lambda x: "_".join(x.split("_")[1:]))
        adata.obs["Sample_Name"] = adata.obs.alignment_sample_origin
        annot_obs = adata.obs.merge(sample_annotations, how = "left", on = "Sample_Name")
        annot_obs.index = adata.obs.index
        adata.obs = annot_obs
        adata.obs = adata.obs.drop(labels = "Sample_Name", axis = 1)
    
    # add gene annotations
    if args.reference is not None:
        adata = add_gene_annotations(args, adata)
    
    # add fraction mitochondrial
    mt_gene_mask = adata.var.mitochondrial
    mt_counts = adata.layers['raw'][:, mt_gene_mask].sum(1)            
    perc_mito = mt_counts.reshape(-1) / adata.obs['n_counts'].values
    adata.obs['perc_mito'] = perc_mito.reshape(-1).tolist()[0]
    
    # add fraction mitochondrial
    if 'Rn45s' in adata.var_names:
        Rn45s_mask = adata.var_names == 'Rn45s'
        perc_RRNA = adata.layers['raw'][:, Rn45s_mask].sum(1)
        adata.obs['perc_rrna'] = perc_RRNA.reshape(-1).tolist()[0]
        adata.obs['perc_rrna'] = adata.obs['perc_rrna'] / adata.obs['n_counts']

    # save anndata
    adata.var = adata.var.infer_objects()
    adata.obs = adata.obs.infer_objects()
    [print(f"{c}: {adata.var[c].dtype}") for c in adata.var.columns]
    [print(f"{c}: {adata.obs[c].dtype}") for c in adata.obs.columns]
    
    print("%d barcodes, %d genes in the anndata." % adata.shape)
    print(f"Saving to {args.path_to_h5ad}.")
    adata.write_h5ad(args.path_to_h5ad)

    return


#############################################
# __main__
#############################################


if __name__ == "__main__":
    main()