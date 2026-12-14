"""Tools for computing an AUCell style rank based score of gene program activity"""
import pandas as pd
import numpy as np
import numba as nb
import anndata
import scanpy as sc
import multiprocessing
import functools
from scipy import sparse, stats
from typing import Union
import os
import os.path as osp
import configargparse
import time

import logging

logger = logging.getLogger(__name__)


#############################################
# Gene program I/O
#############################################


def load_gene_sets(gmt_path: str) -> dict:
    """Load gene sets from a GMT formatted file.

    Parameters
    ----------
    gmt_path : str
        path to a GMT file

    Returns
    -------
    gene_sets : dict
        keyed by gene set name (str) and valued by lists
        of gene names.
    """

    with open(gmt_path, "r") as f:
        lines = f.readlines()

    module_genes_raw = [x.split("\t")[2:] for x in lines]
    module_names = [x.split("\t")[0] for x in lines]

    # strip off the
    module_genes = []
    for i in range(len(module_genes_raw)):
        module_genes.append([x.strip("\n") for x in module_genes_raw[i]])
    gene_sets = {}
    for i in range(len(module_genes)):
        gene_sets[module_names[i]] = module_genes[i]
    return gene_sets


def gene_sets_dict2table(
    gene_sets: dict,
) -> pd.DataFrame:
    """Convert a dictionary of gene lists to a table
    format for AUCell scoring.

    Parameters
    ----------
    gene_sets : dict
        keyed by gene set name (str) and valued by lists
        of gene names.

    Returns
    -------
    gene_programs_table : pd.DataFrame
        a "tidy" table of gene_program:gene relationships.
        each row is a Program::Gene relationship.
        Program names are the index and gene names are in a "Gene" column.
    """
    dfs = []
    for k in gene_sets.keys():
        df = pd.DataFrame(
            {"Gene": gene_sets[k]},
            index=[k] * len(gene_sets[k]),
        )
        dfs.append(df)
    return pd.concat(dfs, 0)


def _densify(X) -> np.ndarray:
    if type(X) == np.ndarray:
        return X
    else:
        try:
            return X.toarray()
        except TypeError:
            print(f"{type(X)} is unsupported for _densify.")


#############################################
# AUCell scoring
#############################################


def calc_auc1d(
    rankings: np.ndarray,
    rank_cutoff: int,
    max_auc: float,
) -> float:
    """
    Parameters
    ----------
    rankings : np.ndarray
        [N,] array of gene ranks for a given cell.
    rank_cutoff : int
        maximum rank to consider.
    max_auc : float
        maximum possible AUC value.

    Returns
    -------
    auc : float
        area under the curve for a set of genes with ranks
        described in `rankings`.

    Notes
    -----

    AUC = np.diff(x) # number of 'rank steps' each count occupies
    AUC *= y.cumsum() # number of genes we've recovered so far
    AUC = np.sum(AUC)
    AUC /= max_auc

    """
    rankings = rankings[rankings < rank_cutoff]
    sort_idx = np.argsort(rankings)
    x = rankings[sort_idx]
    x = np.concatenate(
        [
            x,
            np.array([rank_cutoff]).reshape(
                1,
            ),
        ]
    )
    y = np.ones(len(x) - 1)  # could replace with weights if desired
    auc = np.sum(np.diff(x) * y.cumsum()) / max_auc
    return auc


def score_one_program(
    group_genes: Union[list, np.ndarray],
    cell_gene_ranks: np.ndarray,
    gene_names: np.ndarray,
    max_genes: int = 2000,
) -> np.ndarray:
    """
    Score a group of genes using the `AUCell` approach.

    Parameters
    ----------
    group_genes : Union[list, np.ndarray]
        set of genes defining a module to score.
    cell_gene_ranks : np.ndarray
        [Cells, Genes] int ranks of all genes in the experiment,
        for all cells, ranked by mean expression level.
        sorted highest `cell_gene_ranks[:, 0]` to lowest
        expression `cell_gene_ranks[:, 1]`.
    gene_names : Union[list, np.ndarray]
        ordered list of gene names for all genes measured
        in the experiment.
    max_genes : int
        maximum number of genes to consider when computing AUC.
        genes that fall below this rank won't contribute to the
        AUC score.

    Returns
    -------
    auc : np.ndarray
        [Cells,] AUC scores for the gene module across all cells.


    Notes
    -----
    See the AUCell code for a description of `max_auc` calculations:
    https://bit.ly/2YVah2Q

    TL;DR - `1` indexing in the original `R` implementation of
    `SCENIC` led to an off-by-one error in the calculation.
    `pyscenic` retains this error for consistency, but we remove it here.
    """
    logger.info("Scoring program starting with: %s" % group_genes[0])

    auc = np.zeros(cell_gene_ranks.shape[0])

    # for each cell, score the activity of the gene program
    for i in range(cell_gene_ranks.shape[0]):

        # get a dataframe matching gene names to gene ranks
        sort_idx = cell_gene_ranks[i, :]
        genes_ranked = pd.DataFrame(
            {"Rank": np.arange(len(sort_idx))},
            index=gene_names[sort_idx],
        )
        genes_ranked_set = set(genes_ranked.index)
        # determine which genes were within the ranking
        # this can differ from `gene_names` if we used `get_row_topk_csr`
        # on a `csr_matrix` instead of `np.argsort(np.ndarray)`.
        group_genes_to_use = [x for x in group_genes if x in genes_ranked_set]
        n_below_detection_genes = len(gene_names) - len(sort_idx)

        # get the rankings for the genes that actually appear in the experiment
        rankings = np.array(
            genes_ranked.loc[group_genes_to_use, "Rank"].tolist(),
        )
        # add "pseudorankings" for genes we don't detect
        # assume these genes all appear "after" the detected genes by rank
        pseudoranks = np.arange(
            len(gene_names), len(gene_names) + n_below_detection_genes
        )

        rankings = np.concatenate(
            [rankings, pseudoranks],
        )

        max_auc = float((max_genes) * len(group_genes))
        auc[i] = calc_auc1d(
            rankings,
            rank_cutoff=max_genes,
            max_auc=max_auc,
        )

    return auc


@nb.njit(cache=True)
def get_row_topk_csr(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    K: int,
    n_col_randfill: int = None,
) -> (np.ndarray, np.ndarray):
    """Get the top-k column indices from each row in a `csr_matrix`

    Parameters
    ----------
    data : np.ndarray
        flat array of non-zero values in the csr_matrix
    indices : np.ndarray
        flat indices for values
    indptr : np.ndarray
        [n_row+1,] array of the `start:stop` index pairs.
        e.g. `data[indptr[i]:indptr[i+1]]` are row `i` non-zero values.
    K : int
        number of top values to return.
    n_col_randfill : int
        number of columns to use when randomly filling remaining values.
        if the number of values in a row is < `K`, indices must be chosen
        to fill with non-zero values.
        passing `None` will leave `-1` for all indices beyond the top `K`,
        while `n_col_randfill: int` will randomly from the zero-valued
        columns and append them to the end of the top-K ranked list.

    Returns
    -------
    max_indices : np.ndarray
        [row, K] int indices of top columns for each row.
    max_values : np.ndarray
        [row, K] values for top columns in each row.

    Notes
    -----
    If there are fewer than `K` non-zero values in a given row,
    either leaves zeros when `randfill=False` or fills with
    random columns selected from the set that is not in `top_inds).

    Uses `nb.jit` to compile, so we have to avoid some of the usual `numpy`
    functions like `np.setdiff1d` below.
    On the plus side, `for` loops are fast.
    """
    m = indptr.shape[0] - 1
    max_indices = np.zeros((m, K), dtype=indices.dtype) - 1
    max_values = np.zeros((m, K), dtype=data.dtype)

    for i in nb.prange(m):
        top_inds = np.argsort(data[indptr[i] : indptr[i + 1]])[::-1][:K]
        # if the number of values in the row is <K, `len(top_inds)<K`
        max_indices[i, : len(top_inds)] = indices[indptr[i] : indptr[i + 1]][top_inds]
        max_values[i, : len(top_inds)] = data[indptr[i] : indptr[i + 1]][top_inds]

        if len(top_inds) < K and n_col_randfill is not None:
            # we fill the remaining top_indices with random column indices
            # that aren't already selected as top indices
            col_range = np.arange(n_col_randfill)
            remaining_cols = np.array(
                [x for x in col_range if x not in max_indices[i, : len(top_inds)]],
                dtype=np.int32,
            )
            ridx = np.random.choice(
                remaining_cols, size=K - len(top_inds), replace=False
            )
            ridx = ridx.astype(indices.dtype)
            max_indices[i, len(top_inds) :] = ridx

    return max_indices.astype(np.int32), max_values


def get_gene_ranks(X, max_genes: int) -> np.ndarray:
    """Rank genes from highest to lowest values"""
    if type(X) == np.ndarray:
        R = np.argsort(X, 1)[:, ::-1]  # highest to lowest ranks
    elif type(X) == sparse.csr_matrix:
        # _ discards values
        R, _ = get_row_topk_csr(
            data=X.data,
            indices=X.indices,
            indptr=X.indptr,
            K=max_genes,
            n_col_randfill=X.shape[1],
        )
    else:
        msg = f"{type(X)} is not a supported type for ranking genes."
        raise TypeError(msg)

    return R


def score_program_activity(
    adata: anndata.AnnData,
    gene_groups: pd.DataFrame,
    max_genes: int = 1500,
    multiprocess: bool = False,
    densify: bool = False,
) -> pd.DataFrame:
    """
    Score the activity of each gene program using a rank-based
    metric similar to AUCell.

    Parameters
    ----------
    adata : anndata.AnnData
        [Cells, Genes] where values are expression counts.
    gene_groups : pd.DataFrame
        [Group, Gene], indexed by group. data is "tidy", such that
        each row specifies a single Group::Gene relationship.
    max_genes : int
        maximum number of genes to consider in AUC calculation.
        should be smaller than the the total number of genes detected
        in the majority of cells.
    multiprocess : bool
        use multiprocessing. may cause memory errors with large
        [Cells, Genes] arrays.

    Returns
    -------
    auc : pd.DataFrame
        [Cells, Programs] where values are Area Under the Curve

    Notes
    -----
    Computes the AUC for a gene program as area under the curve
    [Total Genes Observed v. Number of Program Genes Recovered]
    until all genes are recovered or a stopping criteria for the
    number of genes to observe is reached.

    If `max_genes` is larger than the number of genes detected in
    a given cell, zero-count genes are ranked *randomly*. We want
    to avoid this noisy procedure, so we should set `max_genes` low
    enough to avoid this pathology when possible.
    """
    # get gene ranks
    X = adata.X
    if densify:
        # convert to dense, no-op for dense matrices
        X = _densify(X)
    start_ranking = time.time()
    logger.info("Ranking genes")
    cell_gene_ranks = get_gene_ranks(X=X, max_genes=max_genes)
    end_ranking = time.time()
    logger.info(f"Done ranking.\n\tTime: {end_ranking-start_ranking}")
    gene_names = np.array(adata.var_names.tolist())

    groups = np.unique(gene_groups.index.astype("str"))

    all_group_genes = []
    for j, g in enumerate(groups):
        group_genes = gene_groups.loc[g, "Gene"].tolist()
        all_group_genes.append(group_genes)

    if multiprocess:
        part_score_one_program = functools.partial(
            score_one_program,
            cell_gene_ranks=cell_gene_ranks,
            gene_names=gene_names,
            max_genes=max_genes,
        )

        P = multiprocessing.Pool()
        res = list(P.map(part_score_one_program, all_group_genes))
        P.close()

    else:
        res = []
        for group_genes in all_group_genes:
            aucs = score_one_program(
                group_genes=group_genes,
                cell_gene_ranks=cell_gene_ranks,
                gene_names=gene_names,
                max_genes=max_genes,
            )
            res.append(aucs)

    if len(res) > 0:
        auc = np.stack(res, 1)
    else:
        auc = res[0].reshape(-1, 1)

    return auc


def find_leading_edge_genes(
    x: np.ndarray,
    gene_names: np.ndarray,
    group_genes: np.ndarray,
) -> list:
    """Identify genes on the "leading edge" of the cumulative
    distribution, similar to "leading edge" analysis in GSEA.

    Parameters
    ----------
    x : np.ndarray
        [Genes,] gene expression levels (ranked or unranked).
    gene_names : np.ndarray
        names for genes in `x`.
    group_genes : np.ndarray
        genes in the gene set to score.

    Returns
    -------
    leading_genes : list
        str leading edge gene names.

    Notes
    -----
    Similar to the method of GSEA, we compute a running "enrichment"
    score by walking down the ranked gene list and counting genes
    in the set as +1 and genes out of the set as -1.
    However, because we're operating on raw profiles rather than
    contrast scores, we don't see convex curves as in GSEA.
    For this reason, we compute the first derivative of the
    enrichment score, and take all genes before the minimum to
    be on the leading edge.
    """
    sort_idx = np.argsort(x)
    genes_ranked = pd.DataFrame(
        {"Rank": np.arange(len(gene_names))},
        index=gene_names[sort_idx],
    )

    group_genes_to_use = [x for x in group_genes if x in gene_names]

    ranked_genes_to_use = genes_ranked.loc[group_genes_to_use].sort_values(
        "Rank", ascending=True
    )
    rank = np.array(ranked_genes_to_use["Rank"])
    d_rank = rank[:-1] - rank[1:]
    cum_d_rank = np.cumsum(-d_rank)

    enrich_score = np.arange(1, ranked_genes_to_use.shape[0]) - cum_d_rank
    d_enrich_score = enrich_score[1:] - enrich_score[:-1]
    cutoff_idx = np.argmin(d_enrich_score)

    leading_genes = ranked_genes_to_use.iloc[:cutoff_idx, :].index.tolist()
    return leading_genes


def leading_edge_by_group(
    adata: anndata.AnnData,
    groupby: str,
    gene_groups: pd.DataFrame,
) -> pd.DataFrame:
    """Identify leading edge genes that drive gene set scores
    for all cells in specified groups.

    Parameters
    ----------
    adata : anndata.AnnData
        [Cells, Genes] object.
    groupby : str
        group variable in `adata.obs` to use for leading edge
        gene estimation.
    gene_groups : pd.DataFrame
        [Group, Gene], indexed by group. data is "tidy", such that
        each row specifies a single Group::Gene relationship.

    Returns
    -------
    leading_edge_genes : pd.DataFrame
        leading edge genes for each group in each gene set.
        [Group, Program, Leading_Edge]
    """
    leading_edge_genes = []

    # get the counts matrix as an np.ndarray
    if type(adata.X) == np.ndarray:
        X = adata.X
    else:
        try:
            X = adata.X.toarray()
        except:
            msg = "`adata.X.toarray()` is not `np.ndarray` and lacks `.toarray()`"
            raise ValueError(msg)

    for group in np.unique(adata.obs[groupby]):
        g_df = pd.DataFrame(
            {
                "Group": group,
                "Program": [0] * len(np.unique(gene_groups.index)),
                "LeadingEdge": ["0"] * len(np.unique(gene_groups.index)),
            }
        )
        bidx = adata.obs[groupby] == group
        x = X[bidx, :].mean(0)

        for i, gene_set in enumerate(np.unique(gene_groups.index)):
            le_genes = find_leading_edge_genes(
                x=x,
                gene_names=np.array(adata.var_names),
                group_genes=gene_groups.loc[gene_set, "Gene"].tolist(),
            )
            g_df.iloc[i, :] = (
                group,
                gene_set,
                ";".join(le_genes),
            )

        leading_edge_genes.append(
            g_df,
        )

    leading_edge_genes = pd.concat(leading_edge_genes, 0)
    return leading_edge_genes


#############################################
# main
#############################################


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

    if hasattr(adata, "raw"):
        del adata.raw

    return adata


def make_parser():
    parser = configargparse.ArgParser(
        description="Score the activity of gene programs using the AUCell approach",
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
    gene_prog_help = 'path to a "tidy" table of gene programs.\n'
    gene_prog_help += "each row is a Program::Gene relationship.\n"
    gene_prog_help += (
        'Program names are the index and gene names are in a "Gene" column.\n'
    )
    gene_prog_help += "Can also provide GMT formatted gene sets."
    parser.add_argument(
        "--gene_programs_table",
        type=str,
        help=gene_prog_help,
    )
    parser.add_argument(
        "--max_genes",
        type=int,
        default=2000,
        help="maximum number of genes to consider for AUCell scoring.",
    )
    parser.add_argument(
        "--multiprocess",
        action="store_true",
        help="use multiprocessing. large datasets lead to `MemoryError`.",
    )
    parser.add_argument(
        "--plot_umap",
        action="store_true",
        help="plot each gene program on a UMAP projection.",
    )
    parser.add_argument(
        "--leading_edge_groupby",
        type=str,
        default=None,
        help="groupby variable for leading edge gene identification.",
    )
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()

    # load expression data
    adata = load_data(data=args.data)
    print("%d cells and %d genes are present in the input object." % adata.shape)

    if args.plot_umap:
        if "X_umap" not in adata.obsm.keys():
            msg = "X_umap must be in adata.obsm for plotting."
            raise ValueError(msg)

    # load gene programs table
    if osp.splitext(args.gene_programs_table)[-1] == ".gmt":
        # convert GMT gene sets to a gene programs table
        gene_sets = load_gene_sets(
            gmt_path=args.gene_programs_table,
        )
        gene_programs = gene_sets_dict2table(
            gene_sets=gene_sets,
        )
    else:
        gene_programs = pd.read_csv(
            args.gene_programs_table,
            index_col=0,
        )
    if "Gene" not in gene_programs.columns:
        msg = 'no "Gene" column in the `gene_programs_table`'
        raise ValueError(msg)

    n_programs = len(np.unique(gene_programs.index))
    print(f"Found {n_programs} gene programs to score.")
    print(np.unique(gene_programs.index))

    # score gene program activity
    aucs = score_program_activity(
        adata=adata,
        gene_groups=gene_programs,
        max_genes=args.max_genes,
        multiprocess=args.multiprocess,
    )

    # save AUCs as an array in `adata.uns`.
    # as of now, `pd.DataFrames` can't be stored in `.obsm`.
    os.makedirs(args.out_path, exist_ok=True)

    programs = np.unique(gene_programs.index.astype("str"))
    aucs_df = pd.DataFrame(aucs, columns=programs, index=adata.obs_names)
    aucs_df.to_csv(
        osp.join(args.out_path, "auc_scores.csv"),
    )

    adata.uns["X_aucell"] = aucs_df

    # store the bare array in `.obsm` so it can be used to
    # construct latent representations with other utilities
    adata.obsm["X_aucell"] = np.array(aucs_df)

    if args.out_path is not None:
        save_path = osp.join(args.out_path, osp.basename(args.data))
        print("Saving the filtered object to %s" % save_path)
        adata.write_h5ad(save_path)
    else:
        print("Performing filtering in place...")
        adata.write_h5ad(args.data)

    if args.leading_edge_groupby is not None:

        if args.leading_edge_groupby not in adata.obs.columns:
            msg = f"{args.leading_edge_groupby} is not in `adata.obs`"
            raise ValueError(msg)

        leading_edge_genes = leading_edge_by_group(
            adata=adata,
            gene_groups=gene_programs,
            groupby=args.leading_edge_groupby,
        )
        leading_edge_genes.to_csv(
            osp.join(args.out_path, "leading_edge_genes.csv"),
        )

    # plot after saving adata so we don't pollute `.obs`
    # with a potentially large number of variables
    if args.plot_umap:
        print("Plotting AUC scores")
        # set figure output path
        out_path = (
            args.out_path if args.out_path is not None else osp.split(args.data)[0]
        )
        sc.settings.figdir = out_path
        sc.set_figure_params(dpi_save=300)

        for program in aucs_df.columns.tolist():
            # plot a UMAP with program activity for each program
            adata.obs[program + "_auc"] = np.array(aucs_df[program])

            sc.pl.umap(
                adata,
                color=program + "_auc",
                cmap="viridis",
                save=f"_{program}_auc.pdf",
            )

    return


#############################################
# __main__
#############################################


if __name__ == "__main__":
    main()
