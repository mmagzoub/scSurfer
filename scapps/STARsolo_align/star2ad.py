"""Align a set of FASTQs and generate a counts matrix h5ad using
kallisto | bustools
"""
import os
import os.path as osp
import gzip
import configargparse
import numpy as np
import pandas as pd
import glob
from datetime import datetime
import slurm
import subprocess
import scanpy as sc
import anndata

import scipy.sparse as sparse

# for barcode thresholding
from skimage.filters import threshold_otsu

# for knee plot
import matplotlib.pyplot as plt
import matplotlib  # for types
import seaborn as sns

import multiprocessing

# kallisto bustools references
REFERENCES = {
    "mouse": "/scratch3/mo/singlecell/references/mouse/star_solo",
    # "mouse_rrna": "/scratch3/mo/singlecell/references/mouse/RRNA/star_RRNA",
    "mouse_rrna" : "/scratch3/mo/singlecell/references/mouse/star_mm10_rRNA",
    "human" : "/scratch3/mo/singlecell/references/human/star_GRCh38"
    # "mouse": "/scratch3/mo/singlecell/references/mouse/mask_rdna/star_solo"
}

# https://www.ncbi.nlm.nih.gov/nuccore/577019615

WHITELIST = {
    "10xv3": "/scratch3/mo/singlecell/references/10x_whitelist/3M-february-2018.txt",
    "10xv2": "/scratch3/mo/singlecell/references/10x_whitelist/737K-august-2016.txt",
    "multiome": "/scratch3/mo/singlecell/references/10x_whitelist/737K-arc-v1.txt",
    "visium": "/scratch3/mo/singlecell/references/10x_whitelist/visium-v1.txt"
}

#############################################
# calico `platform/` sample sheet processing
#############################################


def read_calico_sample_sheet(
    sample_sheet_path: str,
    fastq_suffix: str,
) -> pd.DataFrame:
    """Read a sample sheet as formated by the Calico
    `data_platform`

    Parameters
    ----------
    sample_sheet_path : str
        path to a sample sheet CSV.

    Returns
    -------
    sample_sheet : pd.DataFrame
        cols  - [
            'Lane',
            'Sample_Name',
            'Lane',]
    """
    
    EXPECTED_COLS = ["Sample_Name"]
    FASTQ_COLS = ["Read 1", "fastqs_dir"]

    sample_sheet = pd.read_csv(
        sample_sheet_path,
        delimiter=","
        # skiprows=data_start_idx,
    )
    # remove trailing and leading spaces from column names
    sample_sheet.columns = [x.strip(" ") for x in sample_sheet.columns]
    
    # sanity check the sample sheet
    for k in EXPECTED_COLS:
        if k not in sample_sheet.columns:
            msg = f"{k} is not a column in the sample sheet"
            raise ValueError(msg)
    if not any(np.in1d(FASTQ_COLS, sample_sheet.columns)):
        msg = f"one of {', '.join(FASTQ_COLS)} must be a column in sample sheet"
        raise ValueError(msg)

    # locate fastqs using fastqs_dir and sample_name
    if "fastqs_dir" in sample_sheet.columns and "Read 1" not in sample_sheet.columns:
        if "Lane" in sample_sheet.columns:
            sample_sheet = sample_sheet.drop("Lane", axis = 1)
        sample_sheet = sample_sheet[~sample_sheet.duplicated()]

        def find_fastqs(fastq_dir, sample_name):
            fastq_files = glob.glob(os.path.join(fastq_dir, f"*{fastq_suffix}"))
            sample_files = [file for file in fastq_files if f"{sample_name}_" in file]
            sample_files.sort()
            return sample_files

        Reads = []
        for i in range(sample_sheet.shape[0]):
            fastq_dir = sample_sheet.iloc[i]["fastqs_dir"]
            sample_name = sample_sheet.iloc[i]["Sample_Name"]
            fastq_files = find_fastqs(fastq_dir, sample_name)
            Reads += [fastq_files]

        sample_sheet["Read 1"] = Reads
        sample_sheet = sample_sheet.explode("Read 1")
        sample_sheet = sample_sheet[~pd.isna(sample_sheet["Read 1"])]
        
        fastq_suffix2 = fastq_suffix.replace('1', '2')
        print(sample_sheet['Sample_Name'])
        sample_sheet["Read 2"] = sample_sheet["Read 1"].apply(lambda x: x.replace(fastq_suffix, fastq_suffix2))
          
    # find samples that are duplicated across lanes / sampling runs
    dup_bidx = sample_sheet["Sample_Name"].duplicated()
    if np.sum(dup_bidx) > 0:
        print("Duplicate sample names found.")
        # get duplicate sample names
        dup_names = np.unique(sample_sheet.loc[dup_bidx, "Sample_Name"])
        # combine unique fastqs specified for these samples
        # in the first index position
        print(f"Combining unique FASTQs for {len(dup_names)} duplicated samples.")
        for sn in dup_names:
            print(sn)
            u_read_1 = np.unique(
                sample_sheet.loc[sample_sheet["Sample_Name"] == sn, "Read 1"]
            ).tolist()
            u_read_2 = np.unique(
                sample_sheet.loc[sample_sheet["Sample_Name"] == sn, "Read 2"]
            ).tolist()

            read_1 = ",".join(u_read_1)
            read_2 = ",".join(u_read_2)

            sample_sheet.loc[sample_sheet["Sample_Name"] == sn, "Read 1"] = read_1
            sample_sheet.loc[sample_sheet["Sample_Name"] == sn, "Read 2"] = read_2

    # remove duplicated samples
    sample_sheet = sample_sheet.loc[~dup_bidx, :].copy()
    return sample_sheet


#############################################
# kallisto | bustools commands
#############################################

IGNORE_CHARS = {
    " ": "_",
    "+": "p",
    "&": "and",
    ":": "_",
}

def sanitize_str(
    input_: str,
    ignore: dict = IGNORE_CHARS,
) -> str:
    """Sanitize a str given a map of characters to replace"""
    for k, v in ignore.items():
        input_ = input_.replace(k, v)
    return input_

def make_star_cmd(
    row: pd.core.series.Series,
    reference: str,
    out_path: str,
    chemistry: str = "10xv3",
    count_intronic: bool = False,
    count_rrna: bool = False,
    output_bam: bool = False,
    n_gb_mem: int = 48,
    n_cpu: int = 4,
):

    # check paired end reads
    read1_path = row["Read 1"]
    read2_path = row["Read 2"]
    
    read1_paths = read1_path.split(",")
    read2_paths = read2_path.split(",")
    if not len(read1_paths) == len(read2_paths):
        msg = f"Read 1 specifies {len(read1_paths)} files.\n"
        msg += f"{read1_path}\n"
        msg += f"Read 2 specifies {len(read2_paths)} files.\n"
        msg += f"{read2_path}\n"
        msg += "Equal numbers of Read 1 and Read 2 FASTQs are required.\n"
        raise ValueError(msg)
        
    # generate an identification name for the alignment
    # and create output directory
    # date = datetime.today().strftime("%Y%m%d")
    id_name = sanitize_str(row["Sample_Name"])
    # id_name = date + "_" + id_name
    row["id_name"] = id_name
    sample_name = osp.basename(row["Read 1"]).split("_")[0]
    
    sample_out_path = osp.join(out_path, id_name)
    os.makedirs(sample_out_path, exist_ok = True)
    
    if count_rrna:
        counts_out_path = sample_out_path + "/counts_rrna"
    else:
        counts_out_path = sample_out_path + "/counts"
        
    os.makedirs(counts_out_path, exist_ok = True)
    row["h5ad_path"] = sample_out_path

    # counting features
    if count_intronic:
        solo_features = "Gene GeneFull Velocyto"
    else:
        solo_features = "Gene"
    
    # barcode filtering
    barcode_whitelist = WHITELIST[chemistry]
    
    cmd_args = [
        "/scratch3/mo/singlecell/tools/STAR-2.7.10b/source/STAR --runMode alignReads",
        f"--readFilesCommand gunzip -c",
        f'--outFileNamePrefix "{counts_out_path}/"',
        f"--genomeDir {reference}",
        f"--readFilesIn {read2_path} {read1_path}",
        f"--runThreadN {n_cpu}",
        f"--soloFeatures {solo_features}",
        # barcode information
        f"--soloCBwhitelist {barcode_whitelist}",
        "--soloType CB_UMI_Simple",
        "--soloCBstart 1",
        "--soloUMIstart 17",
        "--soloUMIlen 12",
        "--soloBarcodeReadLength 0",
        # "--soloBarcodeReadLength 28",
        # parameters for best agreement with CellRanger
        "--clipAdapterType CellRanger4",
        "--soloCBmatchWLtype 1MM_multi_Nbase_pseudocounts",

        # TODO: add option for dropseq
        # drop-seq params
        # "--soloType CB_UMI_Simple",
        # "--soloCBwhitelist None",
        # "--soloCBstart 1",
        # "--soloCBlen 12",
        # "--soloUMIstart 13",
        # "--soloUMIlen 8", 
        # "--soloBarcodeReadLength 0",
        # "--clipAdapterType Hamming",

        "--soloUMIfiltering MultiGeneUMI_CR",
        "--soloUMIdedup 1MM_CR",
        "--outFilterScoreMin 30",
    ]
    
    # TODO: make flexible for different read length / chemistry types
    #  --soloCBlen 16 --soloUMIstart 17 --soloUMIlen 12 --soloBarcodeReadLength 101
    if output_bam:
        cmd_args += [
            "--outSAMtype BAM SortedByCoordinate",
            "--outSAMunmapped Within",
            "--outSAMattributes Standard",
            f"--limitBAMsortRAM {n_gb_mem * 1000}",
        ]
        
    if count_rrna:
        cmd_args += [
            "--outReadsUnmapped Fastx",
            # RRNA which is very repetitive may have more multi-mappers
            # to lessen the more strict threshold update Multimap params
            "--outFilterMultimapNmax 20",
            "--winAnchorMultimapNmax 20",
            # Compress fastqs of remaining non-rRNA reads
            f"&& gzip {osp.join(counts_out_path, 'Unmapped.out.mate1')}",
            f"&& gzip {osp.join(counts_out_path, 'Unmapped.out.mate2')}"
        ]
    
    # counts rna command
    # f"--readFilesIn {osp.join(rrna_out_path, 'Unmapped.out.mate1')} {osp.join(rrna_out_path, 'Unmapped.out.mate2')}",

    cmd = " ".join(cmd_args)
    row["cmd"] = cmd
    
    return row

# Adapted from
# https://github.com/alexdobin/STAR/issues/774#issuecomment-850477636
def read_star_mtx(
    mtx_path: str,
    count_intronic: bool = False
):
    if not osp.isdir(osp.join(mtx_path, "Solo.out")):
        print (f"no STARsolo output found for {mtx_path}")
        return
    
    # Load Read Counts
    X = sc.read_mtx(
        osp.join(mtx_path, "Solo.out", "Gene/raw/matrix.mtx")
    )
    # Transpose counts matrix to have Cells as rows and Genes as cols as expected by AnnData objects
    X = X.X.transpose()
    
    # Load Genes and Cells identifiers
    obs = pd.read_csv(
        osp.join(mtx_path, "Solo.out", 'Gene/raw/barcodes.tsv'),
        header = None, 
        index_col = 0
    )
    # Remove index column name to make it compliant with the anndata format
    obs.index.name = None

    var = pd.read_csv(
        osp.join(mtx_path, "Solo.out", 'Gene/raw/features.tsv'),
        sep='\t',
        names = ('gene_ids', 'feature_types'),
        index_col = 1
    )
    
    ad = anndata.AnnData(
         X = X, 
         obs = obs, 
         var = var
    )
    ad.var_names_make_unique()
  
    if count_intronic:        
        velocyto_path = osp.join(mtx_path, "Solo.out", "Velocyto", "raw")
        
        # Load the 3 matrices containing Spliced, Unspliced and Ambigous reads
        read_mtx = lambda x: np.loadtxt(x, skiprows = 3, delimiter = " ")
        read_shape = lambda x: (np.loadtxt(x, skiprows = 2, max_rows = 1, delimiter = " "))[0:2].astype(int)
        
        mtxU = read_mtx(osp.join(velocyto_path, "unspliced.mtx"))
        mtxS = read_mtx(osp.join(velocyto_path, "spliced.mtx"))
        mtxA = read_mtx(osp.join(velocyto_path, "ambiguous.mtx"))

        # Extract sparse matrix shape informations from the third row
        shapeU = read_shape(osp.join(velocyto_path, "unspliced.mtx"))
        shapeS = read_shape(osp.join(velocyto_path, "spliced.mtx"))
        shapeA = read_shape(osp.join(velocyto_path, "ambiguous.mtx"))

        # Read the sparse matrix with csr_matrix((data, (row_ind, col_ind)), shape=(M, N))
        # Subract -1 to rows and cols index because csr_matrix expects a 0 based index
        # Traspose counts matrix to have Cells as rows and Genes as cols as expected by AnnData objects
        spliced = sparse.csr_matrix((mtxS[:,2], (mtxS[:,0]-1, mtxS[:,1]-1)), shape = shapeS).transpose()
        unspliced = sparse.csr_matrix((mtxU[:,2], (mtxU[:,0]-1, mtxU[:,1]-1)), shape = shapeU).transpose()
        ambiguous = sparse.csr_matrix((mtxA[:,2], (mtxA[:,0]-1, mtxA[:,1]-1)), shape = shapeA).transpose()

        ad.layers['spliced'] = spliced
        ad.layers['unspliced'] = unspliced
        ad.layers['ambiguous'] = ambiguous
        
    return ad
    

#############################################
# make parser
#############################################


def make_parser():
    parser = configargparse.ArgParser(
        description="Run STARsolo pipeline on a set of platform outputs.",
    )
    parser.add_argument(
        "--config",
        type=str,
        is_config_file=True,
        required=False,
        help="path to a configuration file.",
    )
    parser.add_argument(
        "--reference",
        type=str,
        required=True,
        help="path to star reference or species name: {human, mouse}.",
    )
    parser.add_argument(
        "--sample_sheet",
        type=str,
        required=False,
        default=None,
        help="path to a sample sheet following Calico `platform/` conventions.",
    )
    parser.add_argument(
        "--out_path", 
        type=str, 
        required=True, 
        help="path for h5ad outputs."
    )
    parser.add_argument(
        "--fastq_suffix", 
        type=str, 
        required=False, 
        default="R1_001.fastq.gz",
        help="naming convention for R1 of fastq files."
    )
    parser.add_argument(
        "--chemistry",
        type=str,
        default="10xv3",
        help="experiment chemistry: {10xv2, 10xv3, Visium, Multiome}",
    )
    parser.add_argument(
        "--count_rrna",
        action="store_true",
        help="count rRNA reads and output fastq.gz with remaining reads.",
    )
    parser.add_argument(
        "--count_intronic",
        action="store_true",
        help="count intronic and exonic reads separately.",
    )
    parser.add_argument(
        "--bam",
        action="store_true",
        default=False,
        help="output sorted bam file.",
    )
    parser.add_argument(
        "--slurm_submit",
        action="store_true",
        help="submit alignment jobs using the `slurm` submission system.",
    )
    parser.add_argument(
        "--n_cpu",
        type=int,
        default=4,
        help="number of CPUs per sample for alignment.",
    )
    parser.add_argument(
        "--n_gb_mem",
        type=int,
        default=64,
        help="number of GBs of memory per sample for alignment.",
    )
 
    return parser


def main():

    parser = make_parser()
    args = parser.parse_args()

    # read a sample sheet
    if args.sample_sheet is None:
        sample_sheet_path = osp.join(
            osp.split(args.path_to_fastq)[0],
            "sample_sheet.csv",
        )
        if not osp.exists(sample_sheet_path):
            msg = f"{sample_sheet_path} does not exist."
            raise FileNotFoundError(msg)
    else:
        sample_sheet_path = args.sample_sheet

    sample_sheet = read_calico_sample_sheet(
        sample_sheet_path=sample_sheet_path,
        fastq_suffix = args.fastq_suffix,
    )

    # get a path to the fastqs
    path_to_fastq = osp.split(sample_sheet.loc[sample_sheet.index[0], "Read 1"])[1]

    if args.reference.lower() in REFERENCES.keys():
        reference = REFERENCES[args.reference]
    else:
        reference = args.reference

    alignments_dir = os.path.join(args.out_path, "alignments")
    os.makedirs(alignments_dir, exist_ok = True)
    
    # generate a set of STARsolo commands to perform alignment
    commands = []
    for i in range(sample_sheet.shape[0]):

        row = sample_sheet.iloc[i, :]
        cmd_args = make_star_cmd(
            row=row,
            reference=reference,
            chemistry=args.chemistry,
            out_path=alignments_dir,
            n_cpu=args.n_cpu,
            n_gb_mem=args.n_gb_mem,
            output_bam = args.bam,
            count_intronic=args.count_intronic,
            count_rrna = args.count_rrna,
        )
        commands.append(cmd_args)
    
    commands = pd.DataFrame(commands)

    # print commands before executing
    print("-" * 10)
    print("Commands to execute:")
    for cmd in commands['cmd']:
        print(cmd)
    print("-" * 10)

    # execute commands on slurm or locally
    if args.slurm_submit:
        print("Executing jobs on slurm...")
        jobs = []
        for i in range(commands.shape[0]):
            row = commands.iloc[i]

            job = slurm.Job(
                row["cmd"],
                name="star_count",
                out_file=osp.join(row["h5ad_path"], row["id_name"] + "_count.out"),
                err_file=osp.join(row["h5ad_path"], row["id_name"] + "_count.err"),
                queue="standard",
                cpu=args.n_cpu,
                mem=args.n_gb_mem * 1000
            )
            jobs.append(job)
        slurm.multi_run(jobs, verbose=True)
        
    else:
        print("Executing jobs locally...")
        for i in range(commands.shape[0]):
            row = commands.iloc[i]
            
            print(row["cmd"])
            out_file = open(osp.join(row["h5ad_path"], row["id_name"] + "_count.out"), "w")
            err_file = open(osp.join(row["h5ad_path"], row["id_name"] + "_count.err"), "w")
            p = subprocess.run(
                row["cmd"],
                stdout=out_file,
                stderr=err_file,
                shell=True
            )

            out_file.close()
            err_file.close()

    print("\nSTARsolo counting complete.\n")
    
    print("Converting input to h5ad...")
    for i in range(commands.shape[0]):
        row = commands.iloc[i]
        
        if args.count_rrna:
            mtx_path = osp.join(row['h5ad_path'], 'counts_rrna')
        else:
            mtx_path = osp.join(row['h5ad_path'], 'counts')
        
        # ad = read_star_mtx(mtx_path, args.count_intronic)
        ad = read_star_mtx(mtx_path, False)
        if ad is not None:
            ad.write_h5ad(
                osp.join(mtx_path, "adata.h5ad")
            )
        
    return


#############################################
# __main__
#############################################


if __name__ == "__main__":
    main()
