# BiocManager::install("GSEABase")
# BiocManager::install("AUCell")
args = commandArgs(trailingOnly=TRUE)
library(dplyr)

if (length(args)<3) stop("must specify filename, output path, and gmt file.")

filename <- args[1]
out_path <- args[2]
gmt_file <- args[3]

# if (length(args) > 3) {
#     max_rank = as.numeric(args[4])
# } else {
#     max_rank = 5000
# }
max_rank = 5000

# out_path <- "/scratch3/mo/singlecell/ISR_pulmonary_fibrosis_meta-analysis/data"
# gmt_file <- "/scratch3/mo/singlecell/ISR_pulmonary_fibrosis_meta-analysis/analysis/ISR_genesets.gmt"

gmt_files <- c(
  "/scratch3/mo/singlecell/ISR_pulmonary_fibrosis_meta-analysis/analysis/genesets/currated.gmt",
  "/scratch3/mo/singlecell/ISR_pulmonary_fibrosis_meta-analysis/analysis/genesets/hoffman.gmt",
  "/scratch3/mo/singlecell/ISR_pulmonary_fibrosis_meta-analysis/analysis/ISR_genesets.gmt",
  "/group/mouse_vc/genesets/cellcycle_markers.gmt",
  "/group/mouse_vc/genesets/mh.all.v2023.1.Mm.symbols.gmt",
  # "/group/mouse_vc/genesets/panglao.gmt",
  "/scratch3/mo/singlecell/ISR_pulmonary_fibrosis_meta-analysis/analysis/genesets/REACTOME_EXTRACELLULAR_MATRIX_ORGANIZATION.v2024.1.Mm.gmt"
)

# filename <- "bleo_calico"
# filename <- "upenn"
# filename <- "slim_aorta"
filename <- "ad_joined"
# out_path <- "/scratch3/mo/singlecell/ISR_pulmonary_fibrosis_meta-analysis/data"
# out_path <- "/group/mouse_vc/h5ad/"
out_path <- "/scratch3/mo/singlecell/ISR_pulmonary_fibrosis_meta-analysis/analysis/scanvi_0920"

gmt_file <- gmt_files[1]
# gmt_file <- "/group/mouse_vc/genesets/cellcycle_markers.gmt"
# gmt_file <- "/group/mouse_vc/genesets/panglao.gmt"

score_genesets <- function(gmt_file){
  genesets <- GSEABase::getGmt(gmt_file)
  
  seurat_file <- file.path(out_path, paste0(filename, ".RDS")) 
  if (!file.exists(seurat_file)) stop("must run save_seurat before running aucell.")
  seurat_data <- readRDS(seurat_file)
  expr_matrix <- seurat_data@assays$RNA@data
   
  aucell_results <- AUCell::AUCell_run(
      expr_matrix,
      genesets,
      aucMaxRank = max_rank
  )
  
  aucell_matrix <- t(aucell_results@assays@data$AUC)
  
  as.data.frame(aucell_matrix)
}

aucell_scores <- purrr::map(gmt_files, score_genesets) %>%
  dplyr::bind_cols(.) %>%
  tibble::rownames_to_column(var = 'index')
readr::write_csv(
  aucell_scores,
    file.path('/scratch3/mo/singlecell/ISR_pulmonary_fibrosis_meta-analysis', 'analysis', 'genesets', "all_aucell_scores.csv")
)

for (ob in colnames(aucell_matrix)) {
  seurat_data <- Seurat::AddMetaData(
      seurat_data, 
      metadata = aucell_matrix[,ob], 
      col.name = ob
  )
}


# readr::write_csv(
#   as.data.frame(aucell_matrix),
#   file.path(out_path, "geneset_scores.csv")
# )
# 
# readr::write_csv(
#     as.data.frame(aucell_matrix),
#     file.path(out_path, "aucell_scores.csv")
# )
# saveRDS(seurat_data, file = seurat_file)


# aucell_results <- readRDS("/home/mo/shared_repos/scpipe_vc/test_AUC.RData")
# saveRDS(aucell_results, file="/home/mo/shared_repos/scpipe_vc/test_AUC.RData")
# aucell_seurat <- Seurat::CreateDimReducObject(
#   embeddings = aucell_matrix,
#   key = "AUCell",
#   assay = Seurat::DefaultAssay(vc_subset1),
#   global = TRUE
# )
# vc_subset1[["AUCell"]] <- aucell_seurat
# Seurat::DimPlot(vc_subset1, reduction = "umap", group.by = "HALLMARK_KRAS_SIGNALING_UP")
