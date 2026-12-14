import os
import shutil
import os.path as osp
import math
import pandas as pd
import subprocess
import slurm
import configargparse

# import tables
# import pytables
import numpy as np
import scipy.sparse as sp
import anndata
import scanpy as sc
from typing import Dict, Optional

from skimage.filters import threshold_otsu

from collections import defaultdict 

def make_parser():
    parser = configargparse.ArgParser(
        description="Fit CellBender models to identify cell barcodes and remove background noise."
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
        "--group_by",
        type=str,
        default="Sample_ID",
        help="group cells by this column in obs for seperate cellbender runs"
    )
    parser.add_argument(
        "--n_epoch",
        type=int,
        default=150,
        help="number of epochs for training.",
        required=False
    )
    parser.add_argument(
        "--n_expected_cells",
        type=int,
        default=None,
        help="number of expected cells per sample, for example 10000.",
        required=False
    )
    parser.add_argument(
        "--total_droplets_included",
        type=int,
        default=None,
        help="total number of droplets evaluated per sample, for example 25000.",
        required=False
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
    
    adata = anndata.read_h5ad(
        args.path_to_h5ad
    )
    
    cellbender_dir = osp.join(args.out_path, "cellbender")
    os.makedirs(cellbender_dir, exist_ok = True)
    
    cellbender_groups = list(adata.obs[args.group_by].unique())    
    
    ads = {}
    group_dirs = {}
    group_n_expected_cells = defaultdict(lambda: args.n_expected_cells)
    group_total_droplets = defaultdict(lambda: args.total_droplets_included)
    
    # for group in cellbender_groups:
    #     ad = adata[adata.obs[args.group_by] == group]
        
    #     # m = threshold_otsu(adata.obs["n_counts"])
    #     # threshold = m / 10
    #     # cell_containing_bidx = umis_per_barcode > threshold
    #     # ad.obs["cell_barcode_otsu"] = cell_containing_bidx
        
    #     # if estimated number of cells based on otsu threshold
    #     # is greater than set expected number of cells update
    #     # expectation
    #     n_expected_cells = args.n_expected_cells
    #     n_threshold_cells = sum(ad.obs['cell_barcode_otsu'])
    #     if n_expected_cells is not None and n_threshold_cells > n_expected_cells:
    #         n_expected_cells = math.ceil(n_threshold_cells / 10000) * 10000
    #         print(f"adjusting n_expected_cells to {n_expected_cells} for {group}")
    #         group_n_expected_cells[group] = n_expected_cells

    #     # adjust total_droplets_included  if it looks like there's more
    #     if args.total_droplets_included is not None and args.total_droplets_included < n_expected_cells:
    #         total_droplets_included = 2 * n_expected_cells
    #         total_droplets_included = min(total_droplets_included, ad.shape[0])
    #         group_total_droplets[group] = total_droplets_included

    #     group_dir = osp.join(cellbender_dir, group)
    #     group_dirs[group] = group_dir
    #     os.makedirs(group_dir, exist_ok = True)
    #     ad.write_h5ad(osp.join(group_dir, 'cellbender_in.h5ad'))
        
    # cmds = []
    # jobs = []
    # for group in cellbender_groups:
    #     # output_path = osp.join(
    #     #     group_dirs[group],
    #     #     "cellbender_out.h5",
    #     # )
    #     # input_path = osp.join(
    #     #     group_dirs[group], 
    #     #     'cellbender_in.h5ad'
    #     # )
    #     cmd_args = [
    #         # checkpoint will be saved in working dir
    #         # so have to go to sample dir
    #         f"cd {group_dirs[group]} &&", 
    #         "cellbender remove-background",
    #         f"--epochs {args.n_epoch}",
    #         # f"--input {input_path}",
    #         # f"--output {output_path}",
    #         "--input cellbender_in.h5ad",
    #         "--output cellbender_out.h5",
    #         "--cuda",
    #     ]
    #     if args.n_expected_cells is not None:
    #         cmd_args += [f"--expected-cells {group_n_expected_cells[group]}"]
    #     if args.total_droplets_included is not None:
    #         cmd_args += [f"--total-droplets-included {group_total_droplets[group]}"]
   
    #     cmd = " ".join(cmd_args)
    #     cmds += [cmd]
        
    #     if args.use_slurm:
    #         # generate a slurm job
    #         job = slurm.Job(
    #             cmd,
    #             name="cellbender",
    #             out_file=osp.join(group_dirs[group], "cellbender.out"),
    #             err_file=osp.join(group_dirs[group], "cellbender.err"),
    #             queue="geforce",
    #             gpu=1,
    #             cpu=args.n_cpu,
    #             mem=(args.n_gb_mem + 1) * 1000,
    #             time="72:00:00",
    #         )
    #         jobs += [job]
            
    # if args.use_slurm:
    #     print("Launching slurm jobs")
    #     slurm.multi_run(jobs, verbose=True)
    # else:
    #     print("Running jobs locally")
    #     for cmd in cmds:
    #         subprocess.run(cmd.split(" "))

    cellbender_ads = []
    for group in cellbender_groups:
        # directory for the output
        
        output_path = osp.join(
            group_dirs[group],
            "cellbender_out.h5",
        )
        # cellbender_ad = anndata_from_h5(
        #     output_path,
        #     analyzed_barcodes_only = False
        # )
        if not osp.isfile(output_path):
            continue
            
        cellbender_ad = sc.read_10x_h5(output_path)
        cellbender_contains_cell = pd.read_csv(
            osp.join(
                group_dirs[group],
                "cellbender_out_cell_barcodes.csv"
            ),
            header = None
        )
        cellbender_contains_cell = cellbender_contains_cell[0]
        cellbender_ad.obs['cellbender_barcode'] = False
        cellbender_ad.obs.loc[cellbender_contains_cell] = True
        cellbender_ad.obs['nonambient_counts'] = cellbender_ad.X.sum(axis = 1)
        # cellbender_ad.var = cellbender_ad.var.drop(labels = "ambient_expression", axis = 1)
        # cellbender_ad.uns = {}
        cellbender_ads += [cellbender_ad]
        
    adata_cellbender = anndata.concat(cellbender_ads, join='outer', merge="first")
    adata_cellbender = adata_cellbender[adata.obs_names]
    
    # save results to anndata object
    ambient_counts = adata.obs['n_counts'] - adata_cellbender.obs['nonambient_counts']
    adata.obs['perc_ambient'] = ambient_counts / adata.obs['n_counts']
   
    adata.layers['counts'] = adata_cellbender.X
    adata.obs['cellbender_barcode'] = adata_cellbender.obs['cellbender_barcode']
    adata.obs['cell_barcode'] = adata.obs['cellbender_barcode']
 
    adata.write_h5ad(args.path_to_h5ad)

    return


if __name__ == "__main__":
    main()