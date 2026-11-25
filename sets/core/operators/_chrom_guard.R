# The one rule for a per-chromosome external method run through Rscript (the `min_n` class, README of operators/min_n):
# a contig below the method's minimum, or one the package itself calls too small, is LEFT OUT with one line; it does not
# fail the step (and so not the measure). The pure functions below take numbers, not files, so the rule is tested without
# the package; `chrom_bins` is the only one that reads a cooler.

# TADCompare scores a bin from `window_size` bins on each side, so a contig needs more than two windows to score any bin.
min_bins_for <- function(window_size) 2L * as.integer(window_size) + 1L

# bins of one chromosome in a cooler (NA when the file does not hold the chromosome: that is an error, not a short contig)
chrom_bins <- function(obj, chrom) {
  root <- if (is.null(obj$internal) || identical(obj$internal, "")) "" else sub("/$", "", obj$internal)
  names <- as.character(rhdf5::h5read(obj$path, paste0(root, "/chroms/name")))
  k <- match(chrom, names)
  if (is.na(k)) return(NA_integer_)
  offset <- as.numeric(rhdf5::h5read(obj$path, paste0(root, "/indexes/chrom_offset")))
  as.integer(offset[k + 1] - offset[k])
}

left_out_line <- function(chrom, n_bins, bin_size, min_bins) {
  sprintf("%s (%d bin%s of %d bp; the method needs at least %d)", chrom, as.integer(n_bins), ifelse(n_bins == 1, "", "s"),
          as.integer(bin_size), as.integer(min_bins))
}

# chroms: names; n_bins: bins of each (same order; NA = not in the file, kept so the package reports it); the chromosomes to
# run, those left out and one line for each
split_chroms <- function(chroms, n_bins, min_bins, bin_size) {
  short <- !is.na(n_bins) & n_bins < min_bins
  list(keep = chroms[!short], left_out_chroms = chroms[short],
       left_out = if (any(short)) left_out_line(chroms[short], n_bins[short], bin_size, min_bins) else character())
}

# a package error that says the contig is too small for it (TADCompare: "Matrix 1 is too small to convert to full")
is_too_small <- function(message) grepl("too small", message, fixed = TRUE)

left_out_note <- function(lines) if (length(lines)) paste0("Left out: ", paste(lines, collapse = "; "), ". The method gives no value for them; the other chromosomes are computed.") else character()
