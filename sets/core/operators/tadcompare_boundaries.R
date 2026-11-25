# Run the registered Bioconductor TADCompare package on raw cis cooler pixels.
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

first <- job$inputs$first[[1]]
second <- job$inputs$second[[1]]
p <- job$params
chroms <- unlist(p$chroms)
if (!length(chroms)) chroms <- intersect(read_chroms(first), read_chroms(second))
pre_tads <- p$pre_tads
if (!is.null(pre_tads)) {
  pre_tads <- lapply(pre_tads, function(rows) do.call(rbind, lapply(rows, as.data.frame)))
}
bin_size <- as.integer(first$facts$binning$bin_size)
bins <- vapply(chroms, function(chrom) {
  both <- c(chrom_bins(first, chrom), chrom_bins(second, chrom))
  if (anyNA(both)) NA_integer_ else min(both)
}, 1L)
guard <- split_chroms(chroms, bins, min_bins_for(p$window_size), bin_size)
left_out <- guard$left_out
left_names <- guard$left_out_chroms
chroms <- guard$keep
if (!length(chroms)) stop("every chromosome is below the method's minimum: ", paste(left_out, collapse = "; "))
frames <- lapply(chroms, function(chrom) {
  a <- read_pixels(first, chrom)
  b <- read_pixels(second, chrom)
  regions <- lapply(pre_tads, function(table) table[table$chr == chrom, , drop = FALSE])
  res <- tryCatch(TADCompare(a, b, resolution = bin_size,
                    z_thresh = p$z_thresh, window_size = p$window_size, gap_thresh = p$gap_thresh,
                    pre_tads = if (is.null(pre_tads)) NULL else regions)$TAD_Frame,
                  error = function(e) if (is_too_small(conditionMessage(e))) structure(conditionMessage(e), class = "too_small") else stop(e))
  if (inherits(res, "too_small")) return(res)
  res$chrom <- rep(chrom, nrow(res))
  res
})
small <- vapply(frames, inherits, TRUE, what = "too_small")      # the package's own word for a contig it cannot take
if (any(small)) {
  left_out <- c(left_out, sprintf("%s (the package: %s)", chroms[small], unlist(frames[small])))
  left_names <- c(left_names, chroms[small])
}
frames <- frames[!small]
if (!length(frames)) stop("every chromosome is below the method's minimum: ", paste(left_out, collapse = "; "))
table <- do.call(rbind, frames)
table$condition_a <- rep(first$facts$condition, nrow(table))
table$condition_b <- rep(second$facts$condition, nrow(table))
table <- table[, c("condition_a", "condition_b", "chrom", "Boundary", "Type", "Differential",
                   "Enriched_In", "Gap_Score", "TAD_Score1", "TAD_Score2")]
tallies <- as.data.frame(table(table$Type, useNA = "ifany"), stringsAsFactors = FALSE,
                         responseName = "Count")
names(tallies)[1] <- "Type"
tallies$share <- tallies$Count / nrow(table)
tallies$condition_a <- rep(first$facts$condition, nrow(tallies))
tallies$condition_b <- rep(second$facts$condition, nrow(tallies))
tallies$n_boundaries <- rep(nrow(table), nrow(tallies))

folder <- "result/tadcompare"
dir.create(file.path(job$output_dir, folder), recursive = TRUE, showWarnings = FALSE)
files <- list(boundaries = file.path(folder, "boundaries.tsv"),
              counts = file.path(folder, "type_counts.tsv"))
write.table(table, file.path(job$output_dir, files$boundaries), sep = "\t", row.names = FALSE,
            quote = FALSE, na = "")
write.table(tallies, file.path(job$output_dir, files$counts), sep = "\t", row.names = FALSE,
            quote = FALSE, na = "")
stats <- list(n_boundaries = nrow(table))
if (length(left_out)) stats <- c(stats, list(skipped_chroms = list(chroms = as.list(left_names), why = "too few bins for the method"), data_notes = as.list(left_out_note(left_out))))
write(toJSON(list(files = files, stats = stats), auto_unbox = TRUE), job$result)
