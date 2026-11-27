# diffhic_bin_pairs: replicate-aware differential contacts of one region, each condition against the control, by diffHic's own
# statistical procedure on raw bin-pair counts (diffHic User's Guide, Bioconductor diffHic 1.42.0, the copy shipped in
# the image: doc/diffHicUsersGuide.pdf).
#
# A script entry (D72): runs directly in the bioconductor-diffhic-1.42.0 image as `Rscript diffhic_bin_pairs.R <job.json>`.
# Input: the raw-count region pixel table of every sample (hic_region_matrix or cooler_region_matrix with
# normalization NONE, values observed; columns chrom1 start1 end1 chrom2 start2 end2 value, upper triangle).
# Steps, as the guide gives them:
#   3.6  one ContactMatrix per sample over the region's bins -> mergeCMs (bin pairs with a count in some sample)
#   4.1  count filter: aveLogCPM(asDGEList(data)) >= aveLogCPM(min_mean_count, lib.size = mean(data$totals))
#   4.6  filterDiag: bin pairs on the diagonal removed
#   5.2.1 non-linear (loess) normalisation offsets: csaw normOffsets(data, se.out = TRUE)
#   6.1  design ~ condition (reference condition first); 6.2 estimateDisp; 6.3 glmQLFit(robust = TRUE)
#   7.1  glmQLFTest on each condition coefficient; 7.2.2 Benjamini-Hochberg over the tested bin pairs
suppressMessages({library(diffHic); library(edgeR); library(csaw); library(jsonlite)})

options(digits = 15, scipen = 100)   # full precision, no exponent on bin starts in the TSV
fail <- function(...) { message(...); quit(save = "no", status = 2) }

job <- fromJSON(commandArgs(trailingOnly = TRUE)[1], simplifyVector = FALSE)
p <- job$params
ref <- p$reference_condition; others <- as.character(unlist(p$conditions))
min.count <- as.numeric(p$min_mean_count); fdr <- as.numeric(p$fdr)
if (is.null(ref) || !length(others) || ref %in% others || anyDuplicated(others))
  fail("reference_condition and conditions must name different conditions (the control is not in conditions)")
cool <- job$inputs$pixels; hic <- job$inputs$hic_pixels
if (length(cool) && length(hic)) fail("give the pixel tables of one format: cooler (pixels) or .hic (hic_pixels), not both")
items <- if (length(cool)) cool else hic
if (length(items) < 4) fail("the test needs at least 2 samples in the control and in a compared condition; got ", length(items), " pixel tables")
fact <- function(x, k) { v <- x$facts[[k]]; if (is.null(v)) NA_character_ else as.character(unlist(v)) }
samples <- vapply(items, fact, "", k = "sample")
conds <- vapply(items, fact, "", k = "condition")
for (k in c("region", "region2", "bin_size")) {
  v <- unique(vapply(items, fact, "", k = k))
  if (length(v) != 1) fail("the pixel tables differ in ", k, " (", paste(v, collapse = ", "), "); one region at one bin size is tested")
}
norms <- unique(vapply(items, fact, "", k = "normalization")); kinds <- unique(vapply(items, fact, "", k = "values"))
if (!identical(norms, "NONE") || !identical(kinds, "observed"))
  fail("diffHic models raw counts: every pixel table must be observed values with normalization NONE (got ",
       paste(norms, collapse = ", "), " / ", paste(kinds, collapse = ", "), ")")
if (fact(items[[1]], "region") != fact(items[[1]], "region2"))
  fail("one region against itself is tested (an intra-region map); got ", fact(items[[1]], "region"), " x ", fact(items[[1]], "region2"))
if (anyNA(samples) || anyDuplicated(samples)) fail("every pixel table needs its own sample fact (got ", paste(samples, collapse = ", "), ")")
levels <- c(ref, others)
keep.in <- conds %in% levels
n <- table(factor(conds[keep.in], levels = levels))
if (any(n < 2))
  fail("the test is replicate-aware (edgeR dispersion between replicates): need at least 2 samples in each condition; ",
       paste(names(n), n, sep = " has ", collapse = ", "), " (conditions present: ", paste(unique(conds), collapse = ", "), ")")
items <- items[keep.in]; samples <- samples[keep.in]; conds <- conds[keep.in]
resolution <- as.integer(fact(items[[1]], "bin_size"))

tables <- lapply(items, function(x) read.delim(x$path, colClasses = c("character", "numeric", "numeric", "character", "numeric", "numeric", "numeric")))
all <- do.call(rbind, tables)
chrom <- unique(c(all$chrom1, all$chrom2))
if (length(chrom) != 1) fail("one chromosome per region is tested; the tables hold ", paste(chrom, collapse = ", "))
# the region's bins: contiguous from the first to the last bin start seen in any sample (bins with no contact in any
# sample give only all-zero bin pairs, which mergeCMs drops and the count filter would remove)
first <- min(all$start1, all$start2); last <- max(all$start1, all$start2)
starts <- seq(first, last, by = resolution)
ends <- starts + resolution
ends[length(ends)] <- max(all$end1[all$start1 == last], all$end2[all$start2 == last])
if (any(!(all$start1 %in% starts) | !(all$start2 %in% starts)))
  fail("bin starts are not on the ", resolution, " bp grid of the region")
regions <- GRanges(chrom, IRanges(starts + 1, ends))
cms <- lapply(tables, function(t) {
  m <- matrix(0, length(starts), length(starts))
  m[cbind(match(t$start1, starts), match(t$start2, starts))] <- t$value
  ContactMatrix(m, seq_along(starts), seq_along(starts), regions)
})
names(cms) <- samples
data <- do.call(mergeCMs, cms)
ave.ab <- aveLogCPM(asDGEList(data))
threshold <- aveLogCPM(min.count, lib.size = mean(data$totals))
count.keep <- ave.ab >= threshold
ndiag.keep <- filterDiag(data)
keep <- count.keep & ndiag.keep
if (sum(keep) < 2) fail("fewer than 2 bin pairs pass the count filter (mean count >= ", min.count, ") off the diagonal")
data <- data[keep, ]
data <- normOffsets(data, se.out = TRUE)
# one design over every sample of the compared conditions (dispersion from all replicates), the control first;
# each condition's coefficient tested against the control, BH within each comparison
group <- factor(conds, levels = levels)
design <- model.matrix(~group)
y <- asDGEList(data)
y <- estimateDisp(y, design)
fit <- glmQLFit(y, design, robust = TRUE)
gi <- as.data.frame(interactions(data))
frame <- do.call(rbind, lapply(seq_along(others), function(i) {
  tab <- glmQLFTest(fit, coef = i + 1)$table
  tab$FDR <- p.adjust(tab$PValue, method = "BH")
  data.frame(condition = others[i], reference_condition = ref,
             chrom1 = as.character(gi$seqnames1), start1 = gi$start1 - 1, end1 = gi$end1,
             chrom2 = as.character(gi$seqnames2), start2 = gi$start2 - 1, end2 = gi$end2,
             tab[, c("logFC", "logCPM", "F", "PValue", "FDR")], ave_logcpm = ave.ab[keep])
}))
# diffHic stores bin pairs anchor1 >= anchor2; written as the pixel table orders them (start1 <= start2)
swap <- frame$start1 > frame$start2
frame[swap, c("start1", "end1", "start2", "end2")] <- frame[swap, c("start2", "end2", "start1", "end1")]
frame$direction <- ifelse(frame$FDR <= fdr & frame$logFC > 0, "up",
                          ifelse(frame$FDR <= fdr & frame$logFC < 0, "down", "ns"))
frame <- frame[order(match(frame$condition, others), frame$start1, frame$start2), ]
counts <- lapply(setNames(others, others), function(cn) list(
  n_up = sum(frame$direction == "up" & frame$condition == cn), n_down = sum(frame$direction == "down" & frame$condition == cn)))
where <- file.path(job$output_dir, "result", "diffhic_bin_pairs")
dir.create(where, recursive = TRUE, showWarnings = FALSE)
write.table(frame, file.path(where, "bin_pairs.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(data.frame(sample = samples, condition = conds, library_size = data$totals),
            file.path(where, "samples.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(data.frame(condition = others, reference_condition = ref, region = fact(items[[1]], "region"), bin_size = resolution,
                       n_replicates = as.integer(n[others]), n_reference_replicates = as.integer(n[[ref]]),
                       n_bin_pairs = length(keep), n_below_count = sum(!count.keep), n_diagonal = sum(!ndiag.keep),
                       n_tested = sum(keep), fdr = fdr, min_mean_count = min.count,
                       n_up = vapply(counts, `[[`, 0L, "n_up"), n_down = vapply(counts, `[[`, 0L, "n_down"),
                       common_dispersion = y$common.dispersion),
            file.path(where, "summary.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
# the card's numbers in long form: one row per condition and direction
write.table(data.frame(condition = rep(others, each = 2), reference_condition = ref,
                       direction = rep(c("increased", "decreased"), length(others)),
                       n_bin_pairs = as.vector(rbind(vapply(counts, `[[`, 0L, "n_up"), vapply(counts, `[[`, 0L, "n_down"))),
                       n_tested = sum(keep), fdr = fdr),
            file.path(where, "counts.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
result <- list(
  files = list(bin_pairs = "result/diffhic_bin_pairs/bin_pairs.tsv"),
  facts = list(bin_pairs = list(region = fact(items[[1]], "region"), bin_size = resolution,
                                reference_condition = ref, conditions = as.list(others), fdr = fdr, min_mean_count = min.count)),
  stats = list(n_bin_pairs = length(keep), n_below_count = sum(!count.keep), n_diagonal = sum(!ndiag.keep),
               n_tested = sum(keep), by_condition = counts,
               count_threshold_logcpm = threshold, common_dispersion = y$common.dispersion,
               df_prior_median = median(fit$df.prior),
               replicates = as.list(setNames(as.integer(n), names(n))),
               versions = list(R = R.version.string, diffHic = as.character(packageVersion("diffHic")),
                               edgeR = as.character(packageVersion("edgeR")), csaw = as.character(packageVersion("csaw"))),
               settings = list(normalization = "loess offsets (csaw normOffsets)", library_size = "sum of the region's raw counts",
                               dispersion = "estimateDisp, glmQLFit(robust = TRUE)", test = "glmQLFTest, BH")))
writeLines(toJSON(result, auto_unbox = TRUE, digits = NA), job$result)
for (cn in others) cat(cn, "vs", ref, ": tested", sum(keep), "up", counts[[cn]]$n_up, "down", counts[[cn]]$n_down, "\n")
