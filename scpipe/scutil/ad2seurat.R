library(rhdf5)
library(Matrix)

args = commandArgs(trailingOnly=TRUE)

if (length(args)!=2) stop("must specify filename and output path.")

filename <- args[1]
out_path <- args[2]
# filename <- "VSMC-Fibro_subset_1"
# out_path <- "/scratch3/mo/singlecell/vascular_cal/data/results_10022023"
# filename <- "mgpko_slim"
# out_path <- "/scratch3/mo/singlecell/vascular_cal/data/scpipe_mgp"
# filename <- "slim"
# out_path <- "/scratch3/mo/singlecell/vascular_cal/data/analysis_102023"
# filename <- "slim_aorta"
# out_path <- "/group/mouse_vc/h5ad"
# filename <- "upenn"
# out_path <- "/scratch3/mo/singlecell/ISR_pulmonary_fibrosis_meta-analysis/data"
# filename <- "mgpko_aorta"
# out_path <- "/group/mouse_vc/scpipe_mgpko"
# filename <- "share"
# out_path <- "/group/mouse_vc/analysis/062024"
# filename <- "export"
# out_path <- "/scratch3/mo/singlecell/ISR_pulmonary_fibrosis_meta-analysis/analysis"

filename = "scvi_3L"
out_path <- "/group/mouse_vc/analysis/human"

############### 

h5ad_path = file.path(out_path, paste0(filename, ".h5ad"))
seurat_path = file.path(out_path, paste0(filename, ".h5Seurat"))
rds_path = file.path(out_path, paste0(filename, ".RDS"))
# obs_path = file.path(out_path, "cell_metadata.csv")

h5ad_contents <- rhdf5::h5ls(h5ad_path)
gene.labels <- rhdf5::h5read(h5ad_path, 'var/_index')
cell.labels <- rhdf5::h5read(h5ad_path, 'obs/_index')
# TODO: if you explicitly set the index for your obs then this will be the location.
# add checking for which is the case for a given data object
# cell.labels <- rhdf5::h5read(h5ad_path, 'obs/index')

h5_to_csr <- function(group, h5ad_path){
  data <- rhdf5::h5read(h5ad_path, paste0(group, '/data'))
  indices <- rhdf5::h5read(h5ad_path, paste0(group, '/indices'), bit64conversion = 'bit64')
  indptr <- rhdf5::h5read(h5ad_path, paste0(group, '/indptr'), bit64conversion = 'bit64')
  
  csr.matrix <- Matrix::sparseMatrix(
    i = indices,
    p = indptr,
    x = as.numeric(data),
    dimnames = list(gene.labels, cell.labels),
    index1 = FALSE,
    repr = "C"
  )
  
  csr.matrix
}

# write counts matrix to seurat object
counts.matrix <- h5_to_csr('layers/counts', h5ad_path)
seurat_object <- Seurat::CreateSeuratObject(counts = counts.matrix)
rm(counts.matrix)

# write obs to metadata in seurat object
format_categorical <- function(ob){
  categories <- ob$categories
  values <- ob$codes
  # NA values are coded with -1
  values[values == -1] <- NA
  values <- as.character(values)
  
  map_categories <- categories
  names(map_categories) <- as.character(0:(length(categories) - 1))
  values <- map_categories[values]
  values <- factor(values, levels = categories)
  
  values
}
obs <- rhdf5::h5read(h5ad_path, '/obs')
obs <- purrr::map_df(
  obs, 
  function(ob){
    if (class(ob) == "list" && "categories" %in% names(ob) && "codes" %in% names(ob) ){
      ob = format_categorical(ob)
    } else {
      ob 
    }
  }
)
for (ob in colnames(obs)) {
  seurat_object <- Seurat::AddMetaData(seurat_object, metadata = obs[[ob]], col.name = ob)
}

# write ge matrix to seurat object
RNA.matrix <- h5_to_csr('X', h5ad_path)
seurat_object[['RNA']] <- Seurat::CreateAssayObject(counts = RNA.matrix)
rm(RNA.matrix)

# write additional layers stored in h5ad to seurat object
layers_lvls <- unique( h5ad_contents[grep(h5ad_contents$group, pattern = 'layers'), 'group'] )
layers_lvls <- layers_lvls[layers_lvls !=  "/layers" ]
layers_lvls <- layers_lvls[layers_lvls !=  "/layers/counts"]
layers_matrices <- lapply(layers_lvls, h5_to_csr, h5ad_path)
names(layers_matrices) <- layers_lvls
for(layer in names(layers_matrices)){
  layer_name <- strsplit(layer, '/')[[1]]
  layer_name <- layer_name[length(layer_name)]
  # seurat_object <- Seurat::SetAssayData(seurat_object, slot = 'data', layers_matrices[[layer]], assay = layer_name)
  layer_assay <- SeuratObject::CreateAssayObject(data =  layers_matrices[[layer]])
  seurat_object[[layer_name]] <- layer_assay
}
rm(layers_matrices)

# write reduced representations e.g. pca embeddings to seurat object
obsm_lvls <-  unique( h5ad_contents[grep(h5ad_contents$group, pattern = 'obsm'), 'name'] )
for(group in obsm_lvls){
  group_sntz <- gsub(group, pattern = "X_", replacement = "")
  dimredux_matrix <- rhdf5::h5read(h5ad_path, paste0('obsm/', group))
  dimredux_matrix <- t(dimredux_matrix)
  rownames(dimredux_matrix) <- cell.labels
  dimredux_seurat <- Seurat::CreateDimReducObject(
    embeddings = dimredux_matrix,
    key = toupper(group_sntz),
    assay = Seurat::DefaultAssay(seurat_object),
    global = TRUE
    )
  seurat_object[[group_sntz]] <- dimredux_seurat
}

# save 
SeuratDisk::SaveH5Seurat(
  seurat_object,
  seurat_path,
  overwrite = TRUE
)
saveRDS(seurat_object, file = rds_path)

