# Run the registered Bioconductor TADCompare package on raw cis cooler pixels, once per declared donor pair.
suppressPackageStartupMessages({library(jsonlite); library(rhdf5); library(TADCompare)})
job <- fromJSON(commandArgs(trailingOnly = TRUE)[[1]], simplifyVector = FALSE)
entry <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[[1L]])
source(file.path(dirname(entry), "_chrom_guard.R"))

read_pixels <- function(obj, chrom) {
  file <- obj$path
  root <- if (is.null(obj$internal) || identical(obj$internal, "")) "" else sub("/$", "", obj$internal)
  g <- function(x) paste0(root, "/", x)
  names <- as.character(h5read(file, g("chroms/name")))
  k <- match(chrom, names)
  if (is.na(k)) stop("chromosome ", chrom, " not in ", file)
  chrom_offset <- as.numeric(h5read(file, g("indexes/chrom_offset")))
  lo <- chrom_offset[k]; hi <- chrom_offset[k + 1]          # bins [lo, hi), 0-based
  starts <- as.numeric(h5read(file, g("bins/start"), index = list((lo + 1):hi)))
  bin1_offset <- as.numeric(h5read(file, g("indexes/bin1_offset"), index = list((lo + 1):(hi + 1))))
  rows <- seq_len(tail(bin1_offset, 1) - bin1_offset[1]) + bin1_offset[1]
  if (!length(rows)) return(data.frame(start1 = numeric(), start2 = numeric(), count = numeric()))
  b1 <- as.numeric(h5read(file, g("pixels/bin1_id"), index = list(rows)))
  b2 <- as.numeric(h5read(file, g("pixels/bin2_id"), index = list(rows)))
  ct <- as.numeric(h5read(file, g("pixels/count"), index = list(rows)))
  keep <- b2 < hi
  data.frame(start1 = starts[b1[keep] - lo + 1], start2 = starts[b2[keep] - lo + 1], count = ct[keep])
}

read_chroms <- function(obj) {
  root <- if (is.null(obj$internal)) "" else sub("/$", "", obj$internal)
  as.character(h5read(obj$path, paste0(root, "/chroms/name")))
}

design <- read.delim(job$inputs$design[[1]]$path, check.names = FALSE, quote = "", comment.char = "",
                     na.strings = character(0), stringsAsFactors = FALSE, colClasses = "character")
paired <- design[design$status == "paired", , drop = FALSE]
by_sample <- function(items) {
  out <- list()
  for (obj in items) out[[obj$facts$sample]] <- obj
  out
}
controls <- by_sample(job$inputs$reference)
treated <- by_sample(job$inputs$treatment)
p <- job$params
pre_tads <- p$pre_tads
if (!is.null(pre_tads)) {
  pre_tads <- lapply(pre_tads, function(rows) do.call(rbind, lapply(rows, as.data.frame)))
}
empty <- data.frame(pair = character(), sample_a = character(), sample_b = character(), condition_a = character(),
                    condition_b = character(), chrom = character(), Boundary = numeric(), Type = character(),
                    Differential = character(), Enriched_In = character(), Gap_Score = numeric(),
                    TAD_Score1 = numeric(), TAD_Score2 = numeric(), stringsAsFactors = FALSE)

tasks <- list()
left_out <- character(); left_names <- character()
for (k in seq_len(nrow(paired))) {
  first <- controls[[paired$sample_a[k]]]
  second <- treated[[paired$sample_b[k]]]
  if (is.null(first) || is.null(second)) stop("pair ", paired$pair[k], ": a sample of the design has no matrix")
  chroms <- unlist(p$chroms)
  if (!length(chroms)) chroms <- intersect(read_chroms(first), read_chroms(second))
  bins <- vapply(chroms, function(chrom) {
    both <- c(chrom_bins(first, chrom), chrom_bins(second, chrom))
    if (anyNA(both)) NA_integer_ else min(both)
  }, 1L)
  guard <- split_chroms(chroms, bins, min_bins_for(p$window_size), as.integer(first$facts$binning$bin_size))
  left_out <- union(left_out, guard$left_out); left_names <- union(left_names, guard$left_out_chroms)
  chroms <- guard$keep
  for (chrom in chroms) tasks[[length(tasks) + 1L]] <- list(row = k, first = first, second = second, chrom = chrom)
}
one <- function(task) {
  chrom <- task$chrom
  a <- read_pixels(task$first, chrom)
  b <- read_pixels(task$second, chrom)
  regions <- lapply(pre_tads, function(table) table[table$chr == chrom, , drop = FALSE])
  res <- TADCompare(a, b, resolution = as.integer(task$first$facts$binning$bin_size),
                    z_thresh = p$z_thresh, window_size = p$window_size, gap_thresh = p$gap_thresh,
                    pre_tads = if (is.null(pre_tads)) NULL else regions)$TAD_Frame
  res$chrom <- rep(chrom, nrow(res))
  res$row <- rep(task$row, nrow(res))
  res
}
guarded <- function(task) tryCatch(one(task), error = function(e)
  structure(conditionMessage(e), class = if (is_too_small(conditionMessage(e))) "too_small" else "task_error"))
cores <- max(1L, min(as.integer(job$nproc), length(tasks)))
frames <- if (cores > 1L) parallel::mclapply(tasks, guarded, mc.cores = cores) else lapply(tasks, guarded)
small <- vapply(frames, inherits, TRUE, what = "too_small")     # the package's own word for a contig it cannot take
if (any(small)) {
  gone <- vapply(tasks[small], function(t) t$chrom, "")
  left_out <- union(left_out, unique(sprintf("%s (the package: %s)", gone, unlist(frames[small]))))
  left_names <- union(left_names, gone)
  tasks <- tasks[!small]; frames <- frames[!small]
}
if (!length(frames) && length(left_out)) stop("every chromosome is below the method's minimum: ", paste(left_out, collapse = "; "))
for (k in seq_along(frames)) {
  if (inherits(frames[[k]], "task_error") || inherits(frames[[k]], "try-error") || is.null(frames[[k]])) {
    stop("TADCompare failed for pair ", paired$pair[tasks[[k]]$row], " on ", tasks[[k]]$chrom, ": ", as.character(frames[[k]]))
  }
}
table <- if (length(frames)) do.call(rbind, frames) else NULL
if (is.null(table) || !nrow(table)) {
  table <- empty
} else {
  table$pair <- paired$pair[table$row]
  table$sample_a <- paired$sample_a[table$row]
  table$sample_b <- paired$sample_b[table$row]
  table$condition_a <- paired$condition_a[table$row]
  table$condition_b <- paired$condition_b[table$row]
  table$Boundary <- sprintf("%.0f", table$Boundary)   # whole bp, never 1e+05
  table <- table[, c("pair", "sample_a", "sample_b", "condition_a", "condition_b", "chrom", "Boundary", "Type",
                     "Differential", "Enriched_In", "Gap_Score", "TAD_Score1", "TAD_Score2")]
}

folder <- "result/tadcompare"
dir.create(file.path(job$output_dir, folder), recursive = TRUE, showWarnings = FALSE)
files <- list(boundaries = file.path(folder, "pair_boundaries.tsv"))
write.table(table, file.path(job$output_dir, files$boundaries), sep = "\t", row.names = FALSE,
            quote = FALSE, na = "")
stats <- list(n_pairs = nrow(paired), n_boundaries = nrow(table))
if (length(left_out)) stats <- c(stats, list(skipped_chroms = list(chroms = as.list(left_names), why = "too few bins for the method"), data_notes = as.list(left_out_note(left_out))))
write(toJSON(list(files = files, stats = stats), auto_unbox = TRUE), job$result)
