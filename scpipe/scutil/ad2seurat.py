########################
# convert h5ad to a seurat object #
########################
import numpy as np
import scipy
import anndata
import h5py
import subprocess
import configargparse
import os
import os.path as osp
import re
import time

def make_parser():
    parser = configargparse.ArgParser(
        description="Convert h5ad file to an RDS file of sparse matrix, gene annotations and cell annotations."
    )
    parser.add_argument(
        "--config",
        is_config_file=True,
        required=False,
        help="path to a configuration file.",
    )
    parser.add_argument(
        "--path_to_scutil",
        required=True,
        type=str,
        help="path to scutil library.",
    )   
    parser.add_argument(
        "--data", 
        type=str, 
        help="path to an AnnData `.h5ad` object."
    )
    parser.add_argument(
        "--out_path",
        type=str, 
        default="./",
        help="output path for the rds file."
    )
    return parser


def main():
    # this script also requires a local R installation, R packages rhdf5, Matrix, and h5_2_rds.R
    parser = make_parser()
    args = parser.parse_args()

    rscript_path = osp.join(args.path_to_scutil, "ad2seurat.R")
    metadata_path = os.path.join(args.out_path, "cell_metadata.csv")
    filename = re.sub(".h5ad", "", osp.basename(args.data))
    rds_file = osp.join(args.out_path, f"{filename}.RDS")
    h5ad_file = args.data
    os.makedirs(args.out_path, exist_ok=True)

    t0 = time.time()

    # check files and path
    print("input file: %s" % h5ad_file)
    print("output file: %s" % rds_file)
    print("ad2suerat.R script: %s" % rscript_path)

    # convert h5ad file to a h5 file
    # read input
    ad = anndata.read_h5ad(h5ad_file)
    
    # confirm all matrices are coo type
    def check_sparse(x, layer):
        t0 = time.time()
        if not scipy.sparse.issparse(x):
            print(
                f"Input matrix {layer} is dense, converting to sparse csr"
            )
            x = scipy.sparse.csr_matrix(x)
        
        return x
    
    ad.X = check_sparse(ad.X, "X")
    for layer in ad.layers.keys():
        ad.layers[layer] = check_sparse(ad.layers[layer], layer)

    print("Saving formated anndata object ...")
    ad.write_h5ad(args.data)

    # TODO: where to save var features in seurat object?
    # print("converting anndata.var to group /var/ ...")

    print("Saving obs table ...")
    ad.obs.to_csv(
        metadata_path,
        index=False,
        header=True
    )
    
    print("Convert to Seurat object")
    # call R script to convert h5 file into a rds file.
    t0 = time.time()

    cmd = "Rscript %s %s %s" % (rscript_path, filename, args.out_path)
    subprocess.call(cmd, shell=True)
    subprocess.call(f"rm {metadata_path}", shell=True)
    print("rds file created in %.2f seconds." % (time.time() - t0))

    return

    
################################################################################
# __main__
################################################################################
if __name__ == "__main__":
    main()
