"""Align a set of FASTQs and generate a counts matrix h5ad using
kallisto | bustools
"""
import os
import os.path as osp
import configargparse
import numpy as np
import pandas as pd
import scanpy as sc
import anndata

# for barcode thresholding
from skimage.filters import threshold_otsu

# for knee plot
import matplotlib.pyplot as plt
import matplotlib  # for types
import seaborn as sns

# kallisto bustools references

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
        "--layer", 
        type=str,
        default="raw",
        help="which count values to use from raw or counts."
    )
    

    return parser


##########################################
# sample qc
##########################################

def plot_barcode_kneeplot(
    adata,
    save_path,
    umis_per_barcode,
    threshold,
    cell_containing_bidx
) -> None:
    # estimate if droplet contains cell using cellRanger heuristic
    # umis_per_barcode = np.array(adata.layers['raw'].sum(1)).flatten()
    umis_per_barcode = umis_per_barcode.astype(np.int64)

    # trim barcodes with less than 10 counts for plot aesthetics
    adata = adata[umis_per_barcode > 10]
    n_counts = umis_per_barcode[umis_per_barcode > 10]
    idx = np.argsort(n_counts)[::-1]
    n_positive = int(np.sum(adata.obs["cell_barcode_otsu"]))

    fig, ax = plt.subplots(1, 1, figsize = (6, 4))
    ax.plot(
        np.arange(n_positive),
        n_counts[idx][:n_positive],
        color="green",
    )
    ax.plot(
        np.arange(n_positive, adata.shape[0]),
        n_counts[idx][n_positive:],
        color="gray",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Barcode Rank")
    ax.set_ylabel("UMI Count")
    ax.axhline(
        threshold,
        linestyle="--",
        color="lightgray",
        alpha=0.5,
        linewidth=2.0,
    )
    plt.savefig(
        save_path,
        dpi=300
    )
    
    return 

def get_qc_metrics(
    adata: anndata.AnnData,
) -> anndata.AnnData:
        
    total_reads = adata.obs["n_counts"].sum()
    n_estimated_cells = np.sum(adata.obs["cell_barcode"])
    
    if 'doublet_binary' in adata.obs.columns:
        n_doublets = adata.obs['doublet_binary'].sum()
        p_doublet = n_doublets / n_estimated_cells
    else:
        p_doublet = None

    p_reads_in_cells = (
        adata.obs["n_counts"][adata.obs["cell_barcode"]].sum()
        / total_reads
    )
    median_umis_per_cell = np.median(adata.obs["n_counts"][adata.obs["cell_barcode"]])
    genes_per_cell = np.sum(adata[adata.obs["cell_barcode"]].X > 0, axis=1).reshape(-1).tolist()[0]
    median_genes_per_cell = np.median(genes_per_cell)

    if "spliced" in adata.layers:
        # anndata has spliced/unspliced counts quantified
        n_spliced = adata.layers["spliced"].sum()
        n_unspliced = adata.layers["unspliced"].sum()
        p_reads_in_introns = n_unspliced / (n_spliced + n_unspliced)
    else:
        p_reads_in_introns = None

    sample_qc = {
        'total_reads': total_reads,
        "p_reads_in_cells": p_reads_in_cells,
        "median_umis_per_cell": median_umis_per_cell,
        "median_genes_per_cell": median_genes_per_cell,
        "n_estimated_cells": n_estimated_cells,
        "p_reads_in_introns": p_reads_in_introns,
        "p_doublet": p_doublet,
    }
        
    return sample_qc
        
def plot_alignment_metrics(
    sample_metrics: pd.DataFrame,
    out_path: str,
) -> None:
    """Plot the fraction of reads mapping to cell barcodes vs. the median
    genes per cell with the number of cells as a size scalar.
    """
    sns.set_style("white")
    fig, ax = plt.subplots(1, 1, figsize=(7, 4))
    sns.scatterplot(
        data=sample_metrics,
        x="p_reads_in_cells",
        y="median_umis_per_cell",
        size="n_estimated_cells",
        hue = "Sample_ID",
        ax=ax,
    )
    # ax.axvline(0.7, linestyle="--", color="lightgray", alpha=0.8, linewidth=2.0)
    ax.legend(frameon=False, bbox_to_anchor=(1.0, 1.0), fontsize=10)
    plt.tight_layout()
    plt.savefig(osp.join(out_path, "scatter_alignment_metrics.png"), dpi=300)
    plt.close()
    
    return

def plot_quality_metrics(
    adata,
    qc_df,
    out_path
) -> None:
    
    violin_depth = sc.pl.violin(
        adata[adata.obs.cell_barcode], 
        keys='n_counts', 
        groupby='Sample_ID', 
        log=True,
        rotation=90, 
        stripplot=False,
        show=False
    )
    violin_depth.set_title('Count Depths for Each Sample')
    violin_depth.set_ylabel('')
    plt.show()
    plt.savefig(osp.join(out_path, "violin_read_depth.png"), dpi=300)
    plt.close()
    
    violin_genes = sc.pl.violin(
        adata[adata.obs.cell_barcode], 
        keys='n_genes', 
        groupby='Sample_ID', 
        rotation=90, 
        stripplot=False,
        show=False
    )
    violin_genes.set_title('N Genes Detected for Each Sample')
    violin_genes.set_ylabel('')
    plt.show()
    plt.savefig(osp.join(out_path, "violin_n_genes.png"), dpi=300)
    plt.close()

    violin_mito = sc.pl.violin(
        adata[adata.obs.cell_barcode],
        keys='perc_mito', 
        groupby='Sample_ID', 
        rotation=90,
        stripplot=False,
        show=False
    )
    violin_mito.set_title('Fraction Mitochondrial Reads for Each Sample')
    violin_mito.set_ylabel('')
    plt.show()
    plt.savefig(osp.join(out_path, "violin_frac_mito.png"), dpi=300)
    plt.close()
    
    if "perc_rrna" in adata.obs.columns:
        violin_rrna = sc.pl.violin(
            adata[adata.obs.cell_barcode],
            keys='perc_rrna', 
            groupby='Sample_ID', 
            rotation=90,
            stripplot=False,
            show=False
        )
        violin_rrna.set_title('Fraction rRNA Reads for Each Sample')
        violin_rrna.set_ylabel('')
        plt.show()
        plt.savefig(osp.join(out_path, "violin_frac_rrna.png"), dpi=300)
        plt.close()
        
    if "perc_ambient" in adata.obs.columns:
        violin_ambient = sc.pl.violin(
            adata[adata.obs.cell_barcode],
            keys='perc_ambient', 
            groupby='Sample_ID', 
            rotation=90,
            stripplot=False,
            show=False
        )
        violin_ambient.set_title('Fraction Ambient Reads for Each Sample')
        violin_ambient.set_ylabel('')
        plt.show()
        plt.savefig(osp.join(out_path, "violin_frac_ambient.png"), dpi=300)
        plt.close()
    
    if "doublet_probability" in adata.obs.columns:
        violin_ambient = sc.pl.violin(
            adata[adata.obs.cell_barcode],
            keys='doublet_probability', 
            groupby='Sample_ID', 
            rotation=90,
            stripplot=False,
            show=False
        )
        violin_ambient.set_title('Doublet Score for Each Sample')
        violin_ambient.set_ylabel('')
        plt.show()
        plt.savefig(osp.join(out_path, "violin_doublet_prob.png"), dpi=300)
        plt.close()

    ax = sc.pl.scatter(
        adata, 
        'n_counts', 
        'n_genes', 
        color = 'perc_mito',
        color_map = 'viridis',
        show = False,
        legend_fontweight = 50,
        size = 50
    )
    max_genes = np.percentile(adata[adata.obs.cell_barcode].obs.n_genes, 99.9)
    max_depth = np.percentile(adata[adata.obs.cell_barcode].obs.n_counts, 99.9)
    ax.set_xlim([0, max_depth])
    ax.set_ylim([0, max_genes])
    ax.set_title('Integrated View:\nFraction Mitochondrial, Count Depth by Number of Genes')
    ax.set_xlabel("Count depth")
    ax.set_ylabel("Number of genes")
    plt.show()
    plt.savefig(osp.join(out_path, "scatter_quality_metrics.png"), dpi=300)
    plt.close()
    
    if qc_df.iloc[0]['p_doublet'] is not None:
        ax = sc.pl.scatter(
            adata, 
            'n_counts', 
            'n_genes', 
            color = 'doublet_probability',
            color_map = 'coolwarm',
            # vcenter = 0, 
            show = False,
            legend_fontweight = 50,
            size = 50
        )
        ax.set_xlim([0, max_depth])
        ax.set_ylim([0, max_genes])
        ax.set_title('Integrated View:of doublets, Count Depth by Number of Genes')
        ax.set_xlabel("Count depth")
        ax.set_ylabel("Number of genes")
        plt.show()
        plt.savefig(osp.join(out_path, "scatter_doublet_detection.png"), dpi=300)
        plt.close()
        
        sample_names = qc_df['Sample_ID'].unique()
        sample_names = sample_names.tolist()
        sample_bars = np.arange(len(sample_names))
        # Create bars
        plt.figure()
        plt.bar(sample_bars, qc_df['p_doublet'])
        # Create names on the x-axis
        plt.xticks(sample_bars, sample_names)
        plt.show()
        plt.savefig(osp.join(out_path, "proportion_doublet.png"), dpi=300)
        plt.close()
        
    if qc_df.iloc[0]['p_reads_in_introns'] is not None:
        sample_names = qc_df['Sample_ID'].unique()
        sample_names = sample_names.tolist()
        sample_bars = np.arange(len(sample_names))
        # Create bars
        plt.figure()
        plt.bar(sample_bars, qc_df['p_reads_in_introns'])
        plt.xticks(sample_bars, sample_names, rotation=90)
        plt.show()
        plt.savefig(osp.join(out_path, "proportion_intronic.png"), dpi=300)
        plt.close()

    return


##########################################
# main()
##########################################

def main():
    parser = make_parser()
    args = parser.parse_args()

    print("Generating QC plots...")
    
    align_path = osp.split(args.path_to_h5ad)[0]
    qc_dir = osp.join(align_path, "qc_plots")
    os.makedirs(qc_dir, exist_ok=True)
    
    adata = anndata.read_h5ad(args.path_to_h5ad)
    if "Sample_ID" not in adata.obs.columns:
        adata.obs['Sample_ID'] = adata.obs['alignment_sample_origin']
    
    sample_names = adata.obs.Sample_ID.unique()
    sample_names = sample_names.tolist()
    
    adata.obs['n_genes'] = (adata.layers[args.layer] > 0).sum(1)
    
    input_ads = {}
    for sample in sample_names:
        input_ads[sample] = adata[adata.obs.Sample_ID == sample]

    sample_qcs = []
    for sample_name, ad in input_ads.items():
        ad_X = ad.layers[args.layer]
        
        # cellRanger default method for empty droplets
        n_counts = np.array(ad_X.sum(1)).flatten()
        m = threshold_otsu(n_counts)
        threshold = m / 10
        
        plot_path = osp.join(qc_dir, f"barcode_knee_plot_{sample_name}.png")
        plot_barcode_kneeplot(
            ad,
            plot_path,
            n_counts,
            threshold,
            ad.obs["cell_barcode_otsu"]
        ) 

        # may update n_counts if layer changes from raw
        # to cellbender corrected counts
        ad.obs["n_counts"] = n_counts
        
        print("%d droplets" % sum(n_counts > 0))
        ad_qc = get_qc_metrics(ad)
        ad_qc['Sample_ID'] = sample_name
        sample_qcs.append(ad_qc)

    adata.var["n_cells"] = np.array(np.sum(adata.layers[args.layer] > 0, 0)).flatten()
    
    qc_df = pd.DataFrame(sample_qcs)
    qc_df.to_csv(osp.join(qc_dir, "alignment_stats.csv"))
    plot_alignment_metrics(qc_df, qc_dir)
    plot_quality_metrics(adata, qc_df, qc_dir)
    
    print(f"Saving to {args.path_to_h5ad}.")
    adata.write_h5ad(args.path_to_h5ad)

    return


#############################################
# __main__
#############################################


if __name__ == "__main__":
    main()