suppressPackageStartupMessages(library(DESeq2))
entry <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[[1L]])
source(file.path(dirname(entry), "_deseq2_job_json.R"))

read_tsv <- function(path, ...) {
  read.delim(path, check.names = FALSE, quote = "", comment.char = "",
             na.strings = "", ...)
}

job <- read_job_json(commandArgs(trailingOnly = TRUE)[[1]])
params <- job$params
sheet <- job$inputs$samples[[1]]
annotation <- job$inputs$annotation[[1]]
record <- sheet$facts$count_matrix
if (is.null(record$path)) {
  stop("Declare count_matrix with its path on the RNA sample sheet")
}

samples <- read_tsv(sheet$path, colClasses = "character")
if (!all(c("sample", "condition") %in% names(samples)) ||
    anyNA(samples$sample) || anyNA(samples$condition) || anyDuplicated(samples$sample)) {
  stop("The sample sheet needs unique sample names and a condition for each sample")
}
treated <- sheet$facts$condition
reference <- params$reference_condition
if (is.null(treated) || is.null(reference) || treated == reference ||
    !all(c(treated, reference) %in% samples$condition)) {
  stop("Declare the compared condition on the sample sheet and select a distinct reference_condition present in the sheet")
}

# A column selector is a header name or a 1-based position, given as a number or a string of digits; a header equal to the
# selector as written is the name, so a column with a blank header is named by its position.
column_index <- function(header, selector) {
  hit <- which(header == as.character(selector))
  if (length(hit) > 0L || is.null(selector)) return(hit)
  if (is.numeric(selector) || (is.character(selector) && grepl("^[0-9]+$", trimws(selector)))) {
    return(as.integer(trimws(as.character(selector))))
  }
  hit
}

raw <- read_tsv(record$path, colClasses = "character")
header <- names(raw)
gene_index <- column_index(header, params$gene_id_column)
if (length(gene_index) != 1L || gene_index < 1L || gene_index > ncol(raw)) {
  stop("gene_id_column must identify exactly one count-matrix column")
}
genes <- raw[[gene_index]]
if (anyNA(genes) || anyDuplicated(genes)) {
  stop("The count matrix needs a unique gene ID for every row")
}
count_columns <- match(samples$sample, header)
if (anyNA(count_columns) || any(samples$sample %in% header[duplicated(header)]) ||
    gene_index %in% count_columns) {
  stop("Each sample sheet name must identify exactly one count column distinct from gene_id_column")
}
counts <- as.matrix(raw[, count_columns, drop = FALSE])
storage.mode(counts) <- "double"
if (any(!is.finite(counts)) || any(counts < 0)) {
  stop("The count matrix needs finite, nonnegative counts in its sample columns")
}
rownames(counts) <- genes
rounded <- round(counts)
n_fractional <- sum(counts != rounded)
if (n_fractional > 0 && params$non_integer_counts == "refuse") {
  stop(sprintf("DESeq2 requires integers and the count matrix has %d fractional entries", n_fractional))
}

metadata <- data.frame(condition = relevel(factor(samples$condition), reference),
                       row.names = samples$sample)
block <- params$block_column
design <- ~ condition
design_label <- "~ condition"
if (!is.null(block)) {
  block_index <- column_index(names(samples), block)
  if (length(block_index) != 1L || block_index < 1L || block_index > ncol(samples) || anyNA(samples[[block_index]])) {
    stop("block_column must name a sample sheet column with a value for every sample")
  }
  block <- names(samples)[block_index]
  metadata$block <- factor(samples[[block_index]])
  design <- ~ block + condition
  design_label <- paste("~", block, "+ condition")
}

columns <- c("log2FoldChange", "lfcSE", "pvalue", "padj", "baseMean")
# DESeq2 estimates dispersions from the residual degrees of freedom: with as many samples as the design has
# coefficients (one sample per condition, no replicate anywhere) DESeq() stops. That is a count of samples known only
# here (the sheet is the caller's), so the table is written as usual with empty estimates and the reason in words.
n_coefficients <- ncol(model.matrix(design, metadata))
n_samples <- nrow(metadata)
min_samples <- n_coefficients + 1L
not_evaluable <- if (n_samples < min_samples) {
  sprintf("%d samples needed for DESeq2's dispersion estimate (more samples than the design's %d coefficients: a replicate in at least one condition), %d given",
          min_samples, n_coefficients, n_samples)
} else ""
if (nzchar(not_evaluable)) {
  estimates <- as.data.frame(matrix(NA_real_, nrow(rounded), length(columns), dimnames = list(rownames(rounded), columns)))
} else {
  dds <- DESeqDataSetFromMatrix(countData = rounded, colData = metadata, design = design)
  fit <- DESeq(dds)
  estimates <- as.data.frame(results(fit, contrast = c("condition", treated, reference)))
}

loci <- read_tsv(annotation$path, colClasses = c("chrom" = "character", "gene_id" = "character"))
index <- match(loci$gene_id, rownames(estimates))
placed <- !is.na(index)
n_placed <- length(unique(index[placed]))
placed_estimates <- estimates[index[placed], columns, drop = FALSE]
# Preserve full precision and the package's NA pattern in the exported text.
placed_estimates[] <- lapply(placed_estimates, function(x) ifelse(is.na(x), NA_character_, sprintf("%.17g", x)))
table <- cbind(loci[placed, c("chrom", "start", "end", "gene_id", "strand")], placed_estimates)
path <- "result/expression_deseq2/genes.tsv"
dir.create(dirname(file.path(job$output_dir, path)), recursive = TRUE, showWarnings = FALSE)
write.table(table, file.path(job$output_dir, path), sep = "\t", quote = FALSE, row.names = FALSE)

method <- paste("DESeq2", packageVersion("DESeq2"))
contrast <- paste(treated, "vs", reference)
n_unplaced <- nrow(counts) - n_placed
library_sizes <- colSums(rounded)
result <- list(
  files = list(genes = path),
  facts = list(genes = c(annotation$facts, list(condition = treated, reference_condition = reference, source = method))),
  stats = list(method = method, design = design_label, contrast = contrast,
               n_samples = n_samples, min_n = min_samples, not_evaluable = not_evaluable,
               n_genes_in = nrow(counts), n_genes_placed = n_placed, n_unplaced = n_unplaced,
               n_rounded = n_fractional, library_sizes = as.list(library_sizes),
               data_notes = list(sprintf("%s (%s, %s) rounded %d count entries and placed %d of %d genes (%d unplaced).",
                                         method, design_label, contrast, n_fractional, n_placed, nrow(counts), n_unplaced),
                                 paste("RNA library sizes after rounding:",
                                       paste(names(library_sizes), library_sizes, sep = "=", collapse = ", "))))
)
if (nzchar(not_evaluable)) {
  result$stats$data_notes <- c(result$stats$data_notes, list(paste("No estimate was computed:", not_evaluable)))
}
write_result_json(result, job$result)
